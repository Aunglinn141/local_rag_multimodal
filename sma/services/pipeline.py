import json
from dataclasses import fields
from functools import partial
from pathlib import Path

import numpy as np

from ..algorithms import motion, squat, taichi, visual_motion
from ..algorithms.recognition import boundaries
from ..algorithms.pose import CONTRAST_VERSION, extract_pose
from ..algorithms.schema import DetectedPose, Features, JOINTS, LEGACY_JOINTS, METRICS, POSE_LAYOUT, Pose, Uncomparable
from ..algorithms.segments import action_slice
from ..algorithms.skeleton import has_bones, observe_people, visual_poses
from ..algorithms.scoring import matched
from ..settings import Settings, digest
from ..media import preview_path, reference_preview, render_people, same_recorded_motion
from ..practice import compare_repeat, practice_center_ms, practice_demonstration
from ..storage import arrays, atomic, read_json, write_json
from .resources import acquire


def unpack(kind, path):
    with np.load(path, allow_pickle=False) as data:
        if kind is Pose and "bbox_xyxy" in data:
            kind = DetectedPose
        return kind(
            **{
                f.name: data[f.name].item() if data[f.name].ndim == 0 else data[f.name]
                for f in fields(kind)
            }
        )


def selection_key_for(args, clip):
    selection = ["auto-segment-v1", clip] if args.get("auto_segment") else clip
    # Retain the pose layout and the ability to read pre-enhancement references.
    return [args["preprocessing"], selection] if args.get("preprocessing") else selection


def keys(cfg, versions, model):
    output_joints = model.get("output_joints", list(LEGACY_JOINTS))
    pose = digest(
        [
            versions["pose"],
            model["model_hash"],
            model["device"],
            model["version"],
            model.get("runtime"),
            versions["tracker"],
            versions["sampling"],
            cfg.fps,
            cfg.confidence_min,
        ]
    )
    if cfg.motion_profile == motion.VERSION:
        pose = digest(
            [
                pose,
                motion.VERSION,
                "predicted-box-iou-and-isolated-outliers",
                output_joints,
                model.get("source_layout"),
                model.get("joint_indices"),
            ]
        )
    feature = digest(
        [
            pose,
            versions["normalization"],
            versions["features"],
            versions["smoothing"],
            cfg.smooth_ms,
            cfg.gap_ms,
            cfg.sustained_ms,
        ]
    )
    if cfg.motion_profile == motion.VERSION:
        feature = digest(
            [feature, motion.VERSION, motion.cv2.__version__, output_joints]
        )
    if cfg.smoothing in ("one_euro","savgol"):
        feature = digest([feature,cfg.filter_parameters()])
    return pose, feature


def comparison(user, ref, cfg, declarations, template, phase_ms, get_path, registry):
    quality = dict(
        valid_coverage=user.coverage,
        reference_coverage=ref.coverage,
        comparable=False,
        track_ok=user.track_ok,
        reference_track_ok=ref.track_ok,
    )
    try:
        if any(declarations[k] != template[k] for k in ("action_id", "view", "side")):
            raise Uncomparable("声明的动作、视角或左右方向与模板不一致")
        if not user.track_ok or not ref.track_ok:
            raise Uncomparable("练习片段的单人骨架跟踪不连续" if not user.track_ok else "参考片段的单人骨架跟踪不连续")
        if min(user.coverage, ref.coverage) < cfg.coverage_min:
            raise Uncomparable("可靠关节覆盖不足，请保持全身可见")
        if abs(user.facing - ref.facing) > 0.65 or (
            abs(ref.facing) > 0.24 and user.facing * ref.facing < 0
        ):
            raise Uncomparable("肩部朝向与参考不一致，请检查镜像和机位")
        path, dist = get_path(user, ref, cfg, phase_ms)
        errors, values, confidence = matched(user, ref, path)
        subscores, score = registry.get(cfg, "scoring")(errors, cfg)
        events = registry.get(cfg, "correction")(user, ref, path, errors, values, confidence, cfg)
        quality.update(comparable=True, alignment_distance=dist, path_length=len(path))
        return dict(
            score_status="scored" if score is not None else "partial",
            score=score,
            subscores=subscores,
            quality=quality,
            events=events,
            reason=None if score is not None else "部分分项有效观测不足",
        )
    except Uncomparable as e:
        return rejected(str(e), quality)


def rejected(reason, quality):
    return dict(
        score_status="not_scorable",
        score=None,
        subscores={},
        events=[],
        quality=quality,
        reason=reason,
    )


class Pipeline:
    def __init__(self, store, registry, policy):
        self.store, self.registry, self.policy = store, registry, policy
        self.model = None
        self.model_key = None

    def close(self):
        if self.model is not None:
            self.model.close()
            self.model = None
            self.model_key = None

    def load_model(self, cfg):
        key = cfg.pose, cfg.device
        if self.model_key != key:
            self.close()
            self.model = self.registry.get(cfg, "pose")(cfg)
            self.model_key = key
        return self.model

    def skeleton_video(self, task, tick):
        mid = json.loads(task["payload"])["media_id"]
        media = self.store.one("SELECT * FROM media WHERE id=?", (mid,))
        folder = self.store.cache(media["owner"], media["sha"])
        output = folder / ("skeleton-" + digest([POSE_LAYOUT, CONTRAST_VERSION, task["config"]]) + ".mp4")
        if output.is_file():
            return output
        source = self.store.media_path(media["owner"], mid)
        cfg = Settings.model_validate_json(
            self.store.one("SELECT data FROM config WHERE id=?", (task["config"],))["data"]
        )
        meta = json.loads(media["meta"])
        trace = self.people_trace(media, meta, cfg, tick)
        with acquire(self.policy.encoding, tick):
            people = visual_poses(trace, meta["width"], meta["height"], cfg.confidence_min, cfg.sustained_ms)
            with atomic(output) as tmp:
                render_people(source, tmp, meta, trace["pts"], people, cfg.line_width, tick)
        return output

    def people_trace(self, media, meta, cfg, tick):
        folder = self.store.cache(media["owner"], media["sha"])
        with acquire(self.policy.inference, tick):
            model = self.load_model(cfg)
            sig, _ = keys(cfg, self.registry.versions(cfg), model.identity)
            observations = folder / ("people-" + digest([POSE_LAYOUT, CONTRAST_VERSION, sig]) + ".npz")
            if not observations.is_file():
                source = self.store.media_path(media["owner"], media["id"])
                raw = observe_people(source, meta, model, cfg.fps, tick)
                arrays(observations, **raw)
                return raw
        with np.load(observations, allow_pickle=False) as data:
            return dict(data)

    def observe(self, task, cfg, media, meta, clip, selection_key, auto_segment, tick, cache):
        owner = media["owner"]
        versions = self.registry.versions(cfg)
        folder = self.store.cache(owner, media["sha"])
        with acquire(self.policy.inference, lambda: tick("等待模型", 0.06)):
            model = self.load_model(cfg)
            identity = dict(model.identity)
            pose_sig, signature = keys(cfg, versions, identity)
            pose_path = folder / ("pose-" + digest([POSE_LAYOUT, pose_sig, selection_key]) + ".npz")
            cache["pose"] = pose_path.exists()
            if cache["pose"]:
                pose = unpack(Pose, pose_path)
            else:
                with self.policy.measure(task["id"], "decode_inference"):
                    try:
                        self.policy.check_device(identity)
                        pose = extract_pose(
                            self.store.media_path(owner, media["id"]),
                            meta,
                            *clip,
                            model,
                            cfg,
                            self.registry,
                            lambda p: tick("提取二维骨骼", 0.08 + 0.52 * p),
                            reacquire=auto_segment,
                        )
                    except (BrokenPipeError, OSError, RuntimeError):
                        self.close()
                        raise
                arrays(pose_path, **vars(pose))
                write_json(
                    pose_path.with_suffix(".json"),
                    dict(
                        model=identity,
                        layout=POSE_LAYOUT if pose.xy.shape[1] == len(JOINTS) else cfg.features,
                        joint_names=list(JOINTS[:pose.xy.shape[1]]),
                        pipeline=pose_sig,
                        coordinate_system=meta["coordinate_system"],
                        rotation=meta["rotation"],
                    ),
                )
        return pose, signature, identity

    def features(self, cfg, pose, feat_path, cache):
        cache["features"] = feat_path.exists()
        if cache["features"]:
            features = unpack(Features, feat_path)
        else:
            features = self.registry.get(cfg, "features")(
                pose,
                cfg,
                self.registry.get(cfg, "normalization"),
                self.registry.get(cfg, "smoothing"),
            )
            arrays(
                feat_path,
                **vars(features),
                mask=np.isfinite(features.values),
                features=features.values,
                feature_names=np.asarray([m.name for m in METRICS]),
            )
        return features

    def archived_pose(self, task_id, signature, cfg):
        task = self.store.one("SELECT payload FROM task WHERE id=?", (task_id,))
        args = json.loads(task["payload"])
        media = self.store.one(
            "SELECT owner,sha FROM media WHERE id=?", (args["media_id"],)
        )
        folder = self.store.cache(media["owner"], media["sha"])
        clip = [args["meta"]["start_ms"], args["meta"]["end_ms"]]
        selection = selection_key_for(args, clip)
        for metadata in folder.glob("pose-*.json"):
            meta = json.loads(read_json(metadata))
            sig, stored_signature = keys(
                cfg, self.registry.versions(cfg), meta["model"]
            )
            if signature != stored_signature or sig != meta["pipeline"]:
                continue
            for key in ([POSE_LAYOUT, sig, selection], ["body-head-v2", sig, selection], [sig, selection]):
                path = folder / ("pose-" + digest(key) + ".npz")
                if path.is_file():
                    return unpack(Pose, path), folder / (
                        "features-" + digest([signature, selection]) + ".npz"
                    )
        raise Uncomparable("原任务的骨架缓存不可用，请重新分析原视频")

    def taichi_reference_features(self, ref, cfg):
        if not ref["artifact"]:
            raise Uncomparable("该参考版本尚无可用的太极特征")
        artifact = Path(ref["artifact"])
        if artifact.is_file():
            return unpack(Features, artifact)
        pose, path = self.archived_pose(ref["task"], ref["signature"], cfg)
        segment = json.loads(ref["quality"] or "{}").get("action_segment")
        if segment:
            keep = (pose.pts_ms >= segment[0]) & (pose.pts_ms <= segment[1])
            pose = type(pose)(**{k: v[keep] for k, v in vars(pose).items()})
        return self.features(cfg, pose, path, {})

    def taichi_template(self, ref, cfg, reference=None):
        if not ref["artifact"]:
            raise Uncomparable("该参考版本尚无可用的太极特征")
        artifact = Path(ref["artifact"])
        meta = json.loads(ref["meta"])
        quality = json.loads(ref["quality"] or "{}")
        segment = quality.get("action_segment")
        key = digest(
            [
                taichi.VERSION,
                ref["task"],
                ref["signature"],
                segment,
                meta["phase_ms"],
                cfg.common_min,
            ]
        )
        target = artifact.parent / ("taichi-" + key + ".npz")
        if not target.exists():
            feature = reference or self.taichi_reference_features(ref, cfg)
            pose, _ = self.archived_pose(ref["task"], ref["signature"], cfg)
            arrays(target, **taichi.build(feature, meta["phase_ms"], cfg, pose))
        with np.load(target, allow_pickle=False) as data:
            template = dict(data)
        template["names"] = taichi.phase_names(meta, template["boundaries"])
        return template

    def historical_report_path(self, row):
        folder = self.store.output(row["owner"], row["id"])
        original = folder / "report.json"
        report = json.loads(read_json(original))
        if (report.get("taichi", {}).get("version") == taichi.VERSION or
                report.get("provider_versions", {}).get("taichi") == taichi.VERSION):
            return original
        ref = self.store.one(
            "SELECT * FROM reference WHERE id=? AND version=?",
            (row["ref"], row["version"]),
        )
        if not ref or not taichi.applies(refmeta := json.loads(ref["meta"])):
            return original
        target = folder / (taichi.VERSION + "-" + report["scoring_hash"][:12] + ".json")
        if target.exists():
            return target
        task = self.store.one("SELECT payload FROM task WHERE id=?", (row["task"],))
        meta = json.loads(task["payload"])["meta"]
        cfg = Settings.model_validate(report["config"])
        try:
            pose, path = self.archived_pose(row["task"], report["pipeline_hash"], cfg)
            segment = report.get("practice_segment")
            if segment:
                keep = (pose.pts_ms >= segment[0]) & (pose.pts_ms <= segment[1])
                pose = type(pose)(**{k: v[keep] for k, v in vars(pose).items()})
            if not segment:
                raise Uncomparable("原报告未定位到可分析的练习片段")
            feature = self.features(cfg, pose, path, {})
            reference = self.taichi_reference_features(ref, cfg)
            template = self.taichi_template(ref, cfg, reference)
            aligner = self.registry.get(cfg, "alignment")
            baseline = partial(
                comparison, feature, reference, cfg, meta, refmeta, refmeta["phase_ms"],
                aligner, self.registry,
            )
            result = taichi.assess(
                feature,
                pose,
                template,
                cfg,
                meta,
                refmeta,
                reference,
                baseline,
                self.registry.get(cfg, "scoring"),
                target_phase=(report.get("repeat_target") or {}).get("phase"),
            )
            previous_motion = report.get("motion")
            if previous_motion:
                ref_path = Path(ref["artifact"])
                with (np.load(path.with_suffix(".motion.npz"), allow_pickle=False) as u,
                      np.load(ref_path.with_suffix(".motion.npz"), allow_pickle=False) as r):
                    result = motion.assess(feature, reference, dict(u), dict(r), cfg, meta, refmeta,
                                           previous_motion["reviewed"], result,
                                           lambda channel_cost: aligner(feature, reference, cfg, refmeta["phase_ms"],
                                                                        channel_cost=channel_cost))
                for key in ("practice_features", "reference_features", "practice_declarations", "reference_declarations"):
                    if key in previous_motion:
                        result["motion"][key] = previous_motion[key]
        except (Uncomparable, FileNotFoundError) as exc:
            if report.get("score") is not None or "taichi" in report or "motion" in report:
                return original
            result = rejected(str(exc), report["quality"])
        report.update(
            result, definition=motion.DEFINITION if "motion" in result else taichi.DEFINITION,
            annotation_mode="original_skeleton"
        )
        if "motion" in result:
            report["provider_versions"]["taichi"] = taichi.VERSION
        else:
            report["provider_versions"].update(taichi.STAGES)
        report["alignment_hash"] = digest([taichi.VERSION, report["alignment_hash"]])
        report["scoring_hash"] = digest([taichi.VERSION, report["scoring_hash"]])
        write_json(target, report)
        return target

    def visual_comparison(self, media, span, ref, pose, tick, phase=None):
        def load(row, interval):
            folder = self.store.cache(row["owner"], row["sha"])
            path = folder / ("visual-" + digest([visual_motion.VERSION, interval]) + ".npz")
            if path.is_file():
                with np.load(path, allow_pickle=False) as data:
                    return dict(data)
            pack = visual_motion.extract(self.store.media_path(row["owner"], row["id"]),
                                         json.loads(row["meta"]), interval, tick)
            arrays(path, **pack)
            return pack

        if visual_motion.subject_conflict(pose):
            return visual_motion.empty("存在多人或跟踪跳变，无法可靠区分画面运动主体")
        other = self.store.one("SELECT * FROM media WHERE id=?", (ref["media"],))
        metadata = json.loads(ref["meta"])
        bounds = json.loads(ref["quality"]).get("action_segment") or [metadata["start_ms"], metadata["end_ms"]]
        if phase is not None:
            edges, names = boundaries(metadata, bounds)
            if not 1 <= phase <= len(names):
                return visual_motion.empty("所选招式不在示范有效范围内")
            bounds = [int(edges[phase - 1]), int(edges[phase])]
        try:
            return visual_motion.compare(load(media, span), load(other, bounds), pose)
        except (OSError, ValueError, motion.cv2.error):
            return visual_motion.empty("无法读取可比较的画面运动")

    def auxiliary_score(self, report, media, clip, ref, declarations, pose, recognition, tick):
        if recognition and recognition.get("visual"):
            return recognition["visual"]
        assessed = report.get("taichi", {}).get("assessed_segments") or report.get("motion", {}).get("skeleton_segments")
        if report["score_status"] == "scored" or (assessed and assessed["coverage"] >= .5):
            return None
        meta = json.loads(ref["meta"])
        if any(declarations[k] != meta[k] for k in ("view", "side")):
            return None
        if json.loads(ref["quality"] or "{}").get("scoring_reason"):
            return None
        phase = None
        if declarations["action_id"] != meta["action_id"]:
            span = json.loads(ref["quality"]).get("action_segment") or [meta["start_ms"], meta["end_ms"]]
            _, names = boundaries(meta, span)
            if names.count(declarations["action_id"]) != 1:
                return None
            phase = names.index(declarations["action_id"]) + 1
        elif recognition and meta.get("phase_names"):
            positions = {s["phase"] for s in recognition["segments"]}
            if None in positions:
                return visual_motion.empty("同名招式的示范位置还无法确定")
            if len(positions) == 1:
                phase = positions.pop()
        return self.visual_comparison(media, clip, ref, pose, lambda: tick("核对画面运动与节奏", .80), phase)

    def run(self, task, cfg, args, tick, on_score=None, observed=None):
        store = self.store
        media = store.one("SELECT * FROM media WHERE id=?", (args["media_id"],))
        meta = json.loads(media["meta"])
        cache = {}
        clip = [args["meta"].get("start_ms", 0), args["meta"].get("end_ms") or meta["pts_ms"][-1]]
        auto_segment = args.get("auto_segment", False)
        selection_key = selection_key_for(args, clip)
        if observed is not None:
            pose, signature, identity, cache = observed
        else:
            pose, signature, identity = self.observe(
                task, cfg, media, meta, clip, selection_key, auto_segment, tick, cache
            )
        folder = store.cache(media["owner"], media["sha"])
        artifact = folder / ("features-" + digest([signature, selection_key]) + ".npz")
        segment = None
        reference = task["kind"] == "reference"
        ref = None if reference else store.one(
            "SELECT * FROM reference WHERE id=? AND version=?", (args["ref"], args["version"])
        )
        refmeta = args["meta"] if reference else json.loads(ref["meta"])
        specialized = squat.is_squat(refmeta)
        tai = taichi.applies(refmeta)
        multichannel = cfg.motion_profile == motion.VERSION and not specialized
        motion_pack = None
        has_skeleton = reference and has_bones(pose.valid)
        error = None
        feature = None
        tick("定位动作与提取特征", 0.63)
        try:
            if auto_segment and not specialized:
                region = action_slice(pose)
                start = int(pose.pts_ms[region.start]) if region.start else clip[0]
                end = int(pose.pts_ms[region.stop - 1]) if region.stop < len(pose.pts_ms) else clip[1]
                pose = type(pose)(**{k: v[region] for k, v in vars(pose).items()})
                segment = [start, end]
            else:
                segment = clip
            if not (specialized or tai) and reference and any(
                not segment[0] <= t <= segment[1] for t in args["meta"]["phase_ms"]
            ):
                raise Uncomparable("阶段关键点在识别片段之外，请核对原视频上的标记或手动指定起止时间")
            if not specialized:
                feature = self.features(cfg, pose, artifact, cache)
                if multichannel:
                    pack_file = artifact.with_suffix(".motion.npz")
                    cache["motion_features"] = pack_file.is_file()
                    if not cache["motion_features"]:
                        with self.policy.measure(task["id"], "rgb_flow_features"):
                            motion_pack = motion.build(
                                store.media_path(media["owner"], media["id"]),
                                meta,
                                pose,
                                feature,
                                cfg,
                                self.registry,
                                identity,
                                signature,
                                media["sha"],
                                lambda progress: tick(
                                    "提取人体光流与时序特征", 0.63 + progress * 0.08
                                ),
                            )
                        arrays(pack_file, **motion_pack)
                    elif not reference:
                        with np.load(pack_file, allow_pickle=False) as data:
                            motion_pack = dict(data)
        except Uncomparable as e:
            error = str(e)
        if reference:
            if not has_skeleton:
                trace = self.people_trace(media, meta, cfg, lambda: tick("查找全片人物骨架", 0.65))
                people = visual_poses(trace, meta["width"], meta["height"], cfg.confidence_min, cfg.sustained_ms)
                has_skeleton = any(has_bones(np.isfinite(xy).all(axis=1)) for frame in people for xy, _ in frame)
            quality = dict(
                has_skeleton=has_skeleton,
                valid_coverage=float(pose.valid[:, :12].mean()),
                track_ok=bool(feature and feature.track_ok),
                action_segment=segment,
            )
            if specialized:
                tracker, reps, error = squat.analyze(pose, refmeta["view"], cfg.squat)
                template = squat.build_template(reps, cfg.squat) if reps else None
                if template:
                    template["model_hash"] = identity["model_hash"]
                if reps:
                    hold = cfg.squat.dwell_ms + round(2000 / cfg.fps)
                    segment = [max(clip[0], int(reps[0].times[0]) - hold),
                               min(clip[1], int(reps[-1].times[-1]) + hold)]
                quality.update(squat_template=template, squat_count=len(reps), action_segment=segment,
                               track_ok=bool(reps), valid_coverage=tracker.valid_frames/max(1, tracker.frames))
                artifact = folder / ("squat-" + digest([signature, selection_key, refmeta["view"],
                                                       squat.VERSION, cfg.squat.model_dump()]) + ".json")
                write_json(artifact, template or {"reason": error})
            elif tai and feature:
                try:
                    template=taichi.build(feature,refmeta["phase_ms"],cfg,pose)
                    quality["taichi_phases"]=len(template["boundaries"])-1
                    key=digest([taichi.VERSION,task["id"],signature,segment,refmeta["phase_ms"],cfg.common_min])
                    arrays(folder/("taichi-"+key+".npz"),**template)
                except Uncomparable as exc:
                    error=str(exc)
            elif not error and (
                not quality["track_ok"] or quality["valid_coverage"] < cfg.coverage_min
            ):
                error = "有效覆盖或单人跟踪质量不足，请重新录制参考"
            quality["scoring_reason"] = error
            if multichannel:
                quality["motion_profile"] = motion.VERSION
            quality["reason"] = None if has_skeleton else "整段视频中未识别到可以连成骨架的人体关节"
            quality["preview_offset_ms"] = 0
            if segment and has_skeleton:
                preview = preview_path(artifact.parent, *segment)
                if not preview.exists():
                    with (
                        acquire(self.policy.encoding, lambda: tick("等待参考片段", 0.82)),
                        atomic(preview) as tmp,
                    ):
                        reference_preview(
                            store.media_path(media["owner"], media["id"]),
                            tmp,
                            meta,
                            *segment,
                            lambda: tick("生成审核片段", 0.86),
                        )
                pts = meta["pts_ms"]
                quality["preview_offset_ms"] = int(pts[np.searchsorted(pts, segment[0])])
            return dict(
                reference_id=args["ref"],
                reference_version=args["version"],
                quality=quality,
                review_status="ready" if has_skeleton else "rejected",
                artifact=str(artifact),
                signature=signature,
            )
        if ref["signature"] != signature:
            raise Incompatible("模型或特征版本已变更，请重新生成参考模板")
        owner = task["owner"]
        ref_quality = json.loads(ref["quality"])
        stages = self.registry.versions(cfg)
        if tai:
            stages.update(taichi.STAGES)
        if specialized:
            stages.update(normalization="leg_and_torso_scale@" + squat.VERSION,
                          smoothing="timestamped_ema@" + squat.VERSION,
                          features="side_knee_hip_trunk@" + squat.VERSION,
                          alignment="phase_progress_bins@" + squat.VERSION,
                          scoring="weighted_range_distance@" + squat.VERSION,
                          correction="persistent_angle_deviation@" + squat.VERSION)
        align_inputs = [signature, selection_key, ref["task"], stages["alignment"]]
        repeat_phase = (args.get("repeat_target") or {}).get("phase") if tai else None
        if tai:
            align_inputs.extend([self.registry.versions(cfg)["alignment"], cfg.taichi_witness_margin])
            if repeat_phase is not None:
                align_inputs.append({"repeat_phase": repeat_phase})
        if multichannel:
            align_inputs.extend([motion.VERSION, refmeta["phase_ms"]])
        if not specialized:
            align_inputs.extend([
                cfg.progress_window,
                cfg.max_run,
                cfg.common_min,
                cfg.phase_limit,
                cfg.sustained_ms,
                cfg.model_dump()["alignment_scales"],
            ])
        align_key = digest(align_inputs)
        path_file = folder / (("baseline-alignment-" if multichannel else "alignment-") + align_key + ".npz")

        def get_path(u, r, c, phases):
            cache["alignment"] = path_file.exists()
            if cache["alignment"]:
                with np.load(path_file) as data:
                    return data["path"], float(data["distance"])
            path, d = self.registry.get(cfg, "alignment")(
                u, r, c, phases, lambda: tick("时序对齐", 0.72)
            )
            arrays(
                path_file,
                path=path,
                distance=d,
                user_ms=u.pts_ms[path[:, 0]],
                reference_ms=r.pts_ms[path[:, 1]],
            )
            return path, d

        declarations = {key: args["meta"][key] for key in ("action_id", "view", "side")}
        recognition = args.get("recognition")
        visual_only = bool(recognition and recognition["method"] == "visual_motion")
        scoring_inputs = [align_key, declarations]
        if recognition:
            scoring_inputs.append(recognition)
            stages["recognition"] = recognition["version"]
        if multichannel:
            scoring_inputs.extend([motion.VERSION, motion.WEIGHTS, ref["status"] == "published"])
        if tai:
            base_versions=self.registry.versions(cfg)
            scoring_inputs.extend([taichi.FRAME_PAIR_VERSION,cfg.taichi_skeleton_weight,cfg.taichi_form_weight,refmeta.get("phase_names", []),
                                   base_versions["scoring"],base_versions["correction"]])
        if specialized:
            scoring_inputs.append(ref_quality.get("squat_template"))
        else:
            scoring_inputs.extend([
                stages["scoring"],
                stages["correction"],
                cfg.weights,
                cfg.model_dump()["tolerances"],
                cfg.coverage_min,
                cfg.event_ms,
                cfg.merge_ms,
                cfg.event_ratio,
                cfg.trim,
            ])
        scoring_key = digest(scoring_inputs)
        score_file = folder / ("score-" + scoring_key + ".json")
        cache["score"] = score_file.exists()
        with self.policy.measure(task["id"], "alignment_scoring"):
            if cache["score"]:
                report = json.loads(read_json(score_file))
            elif specialized:
                report = squat.assess(pose, args["meta"], refmeta, ref_quality.get("squat_template"),
                                      ref_quality.get("scoring_reason"))
            elif visual_only:
                report = rejected("未找到可靠的连续骨架对应关系，仅提供画面运动辅助分",
                                  dict(valid_coverage=float(pose.valid[:, :12].mean()), comparable=False))
            elif tai:
                try:
                    reference_features=self.taichi_reference_features(ref,cfg)
                    template=self.taichi_template(ref,cfg,reference_features)
                    baseline = partial(
                        comparison, feature, reference_features, cfg, args["meta"], refmeta,
                        refmeta["phase_ms"], get_path, self.registry,
                    )
                    report=taichi.assess(feature,pose,template,cfg,args["meta"],refmeta,reference_features,
                                         baseline,self.registry.get(cfg,"scoring"),target_phase=repeat_phase,
                                         recognized=recognition["segments"] if recognition else None)
                    if error:
                        report["reason"]=error
                except Uncomparable as exc:
                    report=rejected("参考视频："+str(exc),dict(valid_coverage=float(pose.valid[:,:12].mean()),comparable=False))
            elif multichannel and not Path(ref["artifact"]).is_file():
                report = rejected("参考特征缓存缺失",dict(valid_coverage=feature.coverage if feature else 0))
            elif error or ref_quality.get("scoring_reason"):
                report = rejected(
                    error or ("参考视频：" + ref_quality["scoring_reason"]),
                    dict(valid_coverage=float(pose.valid[:, :12].mean()), comparable=False)
                )
            else:
                report = comparison(
                    feature,
                    unpack(Features, ref["artifact"]),
                    cfg,
                    args["meta"],
                    refmeta,
                    refmeta["phase_ms"],
                    get_path,
                    self.registry,
                )
            if multichannel and not cache["score"] and not visual_only:
                ref_artifact = Path(ref["artifact"])
                ref_pack = ref_feature = None
                if (
                    ref_artifact.is_file()
                    and ref_artifact.with_suffix(".motion.npz").is_file()
                ):
                    ref_feature = unpack(Features, ref_artifact)
                    with np.load(
                        ref_artifact.with_suffix(".motion.npz"), allow_pickle=False
                    ) as data:
                        ref_pack = dict(data)
                motion_path = folder / ("alignment-" + align_key + ".npz")

                def motion_align(channel_cost):
                    cache["motion_alignment"] = motion_path.is_file()
                    if cache["motion_alignment"]:
                        with np.load(motion_path, allow_pickle=False) as data:
                            return data["path"], float(data["distance"])
                    path, distance = self.registry.get(cfg, "alignment")(
                        feature,
                        ref_feature,
                        cfg,
                        refmeta["phase_ms"],
                        lambda: tick("多通道时序对齐", 0.77),
                        channel_cost=channel_cost,
                    )
                    arrays(
                        motion_path,
                        path=path,
                        distance=distance,
                        user_ms=feature.pts_ms[path[:, 0]],
                        reference_ms=ref_feature.pts_ms[path[:, 1]],
                    )
                    return path, distance

                report = motion.assess(
                    feature,
                    ref_feature,
                    motion_pack,
                    ref_pack,
                    cfg,
                    args["meta"],
                    refmeta,
                    ref["status"] == "published",
                    report,
                    motion_align,
                )
                if feature is None:
                    report["quality"]["valid_coverage"] = float(pose.valid[:, :12].mean())
                report["motion"].update(
                    practice_features=artifact.name,
                    reference_features=ref_artifact.name,
                    practice_declarations=declarations,
                    reference_declarations={
                        k: refmeta[k] for k in (*declarations, "phase_ms")
                    },
                )
            if not cache["score"]:
                write_json(score_file, report)
        if recognition:
            report["recognition"] = {k: v for k, v in recognition.items() if k != "visual"}
        if tai and not args.get("repeat_target"):
            auxiliary = self.auxiliary_score(report, media, clip, ref, declarations, pose, recognition, tick)
            if auxiliary:
                report["visual_motion"] = auxiliary
                stages["visual_motion"] = visual_motion.VERSION
        ref_media = store.one("SELECT sha,meta FROM media WHERE id=?", (ref["media"],))
        report.update(
            assessment_id=args["assessment"],
            status="completed",
            reference_selection="automatic" if args["meta"].get("automatic_reference") else "manual",
            reference_id=ref["id"],
            reference_version=ref["version"],
            config_version=task["config"],
            pipeline_hash=signature,
            model=identity,
            provider_versions=stages,
            input_sha256=media["sha"],
            reference_sha256=ref_media["sha"],
            alignment_hash=align_key,
            scoring_hash=scoring_key,
            cache=cache,
            duration_ms=meta["duration_ms"],
            practice_segment=segment,
            reference_segment=ref_quality.get("action_segment")
            or [0, json.loads(ref_media["meta"])["duration_ms"]],
            reference_offset_ms=ref_quality["preview_offset_ms"],
            config=cfg.model_dump(),
            definition="相对于此版本参考片段的二维匹配程度。容差和权重为演示配置。",
        )
        export_file = folder / (
            "render-"
            + digest([POSE_LAYOUT, scoring_key, stages["render"], cfg.line_width, cfg.highlight_bgr])
            + ".mp4"
        )
        if specialized:
            report["definition"] = "完整深蹲的同阶段膝、髋及躯干参考匹配分，节奏单独报告。"
            report["provider_versions"]["squat"] = squat.VERSION
        if tai:
            report["definition"]=taichi.DEFINITION
        if multichannel and not visual_only:
            report["definition"] = motion.DEFINITION
            report["provider_versions"].update(motion_profile=motion.VERSION,
                alignment="masked-multichannel-dtw@" + motion.VERSION, scoring=motion.VERSION)
        if target := args.get("repeat_target"):
            report["repeat_target"] = target
            demo = practice_demonstration(report, refmeta["action_id"])
            prior_center = target.get("practice_center_ms")
            if prior_center is not None and compare_repeat(report, demo)["comparable"]:
                current_center = practice_center_ms(report, demo)
                prior = store.one("SELECT owner,media FROM assessment WHERE id=?", (target["assessment_id"],))
                if prior and current_center is not None:
                    report["repeated_footage"] = same_recorded_motion(
                        store.media_path(prior["owner"], prior["media"]), prior_center,
                        store.media_path(media["owner"], media["id"]), current_center,
                    )
        cache["render"] = export_file.is_file()
        if on_score and not cache["render"]:
            on_score(report | dict(annotated_media_id=None, export_error=None, export_status="pending"), export_file)
        try:
            if not cache["render"]:
                with acquire(self.policy.encoding, lambda: tick("等待导出", 0.82)):
                    if export_file.is_file():
                        cache["render"] = True
                    else:
                        with self.policy.measure(task["id"], "encode"), atomic(export_file) as tmp:
                            self.registry.get(cfg, "render")(
                                store.media_path(owner, media["id"]), meta, pose, report, tmp, cfg,
                                lambda: tick("导出骨骼标注", 0.88),
                            )
            report.update(annotated_media_id=args["assessment"], export_error=None, export_status="ready")
        except (ValueError, OSError, RuntimeError) as e:
            report.update(annotated_media_id=None, export_error=str(e), export_status="failed")
        return dict(report=report, export_file=str(export_file))


class Incompatible(ValueError):
    pass
