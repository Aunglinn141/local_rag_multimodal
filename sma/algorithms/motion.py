"""Versioned, experimental four-channel profile for offline video comparison."""

import json

import cv2
import numpy as np

from . import features, flow, scoring
from .schema import BODY_JOINTS, EDGES, JOINTS, METRICS, Uncomparable

VERSION = "multichannel_v1"
WEIGHTS = {"geometry": 0.40, "trajectory": 0.25, "flow": 0.15, "rhythm": 0.20}
# A and B are offline ablations only. The application exposes a single four-channel profile.
STUDY_WEIGHTS = {
    "A": {"geometry": 1.0},
    "B": {"geometry": 0.5, "trajectory": 0.3, "rhythm": 0.2},
    VERSION: WEIGHTS,
}
STUDY_WEIGHTS["D"] = {**{k: 0.9 * w for k, w in WEIGHTS.items()}, "rgb": 0.1}
NAMES = {
    "geometry": "姿态几何",
    "trajectory": "运动轨迹",
    "flow": "光流运动",
    "rhythm": "节奏与连贯性",
    "rgb": "RGB 候选特征",
}
GEOMETRY = [
    i
    for i, m in enumerate(METRICS)
    if m.group in ("upper", "lower", "torso") and not m.name.startswith("upper_")
]
TRAJECTORY = [i for i, m in enumerate(METRICS) if m.group == "trajectory"]
RHYTHM = [i for i, m in enumerate(METRICS) if m.group == "smoothness"]
CAMERA_LIMIT = 0.45  # torso lengths per second, sustained pan/zoom; trial threshold
DEFINITION = "多通道试评 v1，二维参考匹配。权重、尺度与门槛为待验证配置。"


def direction(vector, minimum):
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.divide(
        vector, norm, out=np.full_like(vector, np.nan), where=norm > minimum
    )


def build(
    source, meta, pose, feature, cfg, registry, identity, signature, source_sha, tick
):
    t, xy, confidence, interpolated = features.resample(pose, cfg, single_track=True)
    normalizer = registry.get(cfg, "normalization")
    smooth = registry.get(cfg, "smoothing")
    q, hips, scale = normalizer(xy)
    q, hips = smooth(q, t, cfg), smooth(hips, t, cfg)
    proportions = np.column_stack(
        [
            np.linalg.norm(q[:, 0] - q[:, 1], axis=1),
            np.linalg.norm(q[:, 6] - q[:, 7], axis=1),
            np.linalg.norm(q[:, 4] - q[:, :2].mean(axis=1), axis=1),
            np.linalg.norm(q[:, 5] - q[:, :2].mean(axis=1), axis=1),
        ]
    )
    a, b = np.asarray(EDGES).T
    bones = direction(q[:, b] - q[:, a], 1e-5)
    positions = q[:, [4, 5, 10, 11]] + hips[:, None, :]
    dt = np.diff(t, prepend=t[0]) / 1000

    def derivative(values):
        result = np.full_like(values, np.nan)
        result[1:] = np.diff(values, axis=0) / dt[1:, None, None]
        return result

    velocity = derivative(positions)
    acceleration = derivative(velocity)
    jerk = derivative(acceleration)
    duration_s = (t[-1] - t[0]) / 1000
    derivative_stats = {}
    for name, values, order in (
        ("speed", velocity, 1),
        ("acceleration", acceleration, 2),
        ("jerk", jerk, 3),
    ):
        magnitude = np.linalg.norm(values, axis=2)
        valid = magnitude[np.isfinite(magnitude)]
        # Dimensionless derivatives with respect to relative clip progress.
        if len(valid):
            scaled = valid * duration_s**order
            median = float(np.median(scaled))
            derivative_stats[name] = {
                "median": median,
                "mad": float(np.median(abs(scaled - median))),
                "p90": float(np.quantile(scaled, 0.9)),
                "samples": len(valid),
            }
    step = np.linalg.norm(velocity, axis=2) * dt[:, None]
    arcs = np.full_like(step, np.nan)
    for limb, lengths in enumerate(step.T):
        observed = np.flatnonzero(np.isfinite(lengths))
        if len(observed):
            # Once the global path has a missing stretch, its accumulated
            # length is unknown. Per-frame positions and directions can resume.
            breaks = np.flatnonzero(np.diff(observed) > 1)
            connected = observed[: breaks[0] + 1] if len(breaks) else observed
            arcs[connected, limb] = np.cumsum(lengths[connected])
    flow_data = flow.extract(source, meta, pose, feature, cfg, tick)
    manifest = {
        "profile": VERSION,
        "opencv": cv2.__version__,
        "signature": signature,
        "model": identity,
        "source_sha256": source_sha,
        "fps": cfg.fps,
        "coordinate_system": meta["coordinate_system"],
        "rotation": meta["rotation"],
        "layout": list(BODY_JOINTS),
        "raw_pose_layout": list(JOINTS[: pose.xy.shape[1]]),
        "mirror": False,
        "smoothing": {
            "name": cfg.smoothing,
            "causal": cfg.smoothing != "savgol",
            "parameters": cfg.filter_parameters(),
            "lookahead_ms": 1000
            * max(1, round(cfg.savgol_window_ms * cfg.fps / 2000))
            / cfg.fps
            if cfg.smoothing == "savgol"
            else 0,
        },
        "gap_ms": cfg.gap_ms,
        "normalization": cfg.normalization,
        "scale_px": scale,
        "flow": "LK / background RANSAC similarity / 2x2 ROI",
        "smoothing_delay": {
            "ema": "causal lag",
            "one_euro": "adaptive causal lag",
            "savgol": "centered offline window",
        }.get(cfg.smoothing, "none"),
        "flow_units": "torso/s; energy change in torso/s²; 8 angle bins",
        "flow_max_edge": flow.MAX_EDGE,
        "camera_limit": CAMERA_LIMIT,
        "metrics": [m.name for m in METRICS],
        "weights": WEIGHTS,
        "derivatives_by_relative_time": derivative_stats,
    }
    nearest = np.searchsorted(pose.frame_index, feature.frame_index)
    track = np.where(pose.flags == 0, np.cumsum(pose.flags == 3), -1)
    return dict(
        timestamps_ms=t,
        frame_index=feature.frame_index,
        pose_timestamps_ms=pose.pts_ms,
        pose_frame_index=pose.frame_index,
        pose_xy=pose.xy[nearest],
        confidence=pose.confidence[nearest],
        valid=pose.valid[nearest],
        raw_pose_xy=pose.xy,
        raw_confidence=pose.confidence,
        raw_valid=pose.valid,
        flags=pose.flags,
        track_id=track[nearest],
        resampled_valid=np.isfinite(xy).all(axis=2),
        interpolated=interpolated,
        resampled_confidence=confidence,
        normalized_xy=q.astype("f4"),
        hip_displacement=hips.astype("f4"),
        geometry=feature.values[:, GEOMETRY],
        proportions=proportions.astype("f4"),
        bones=bones.astype("f4"),
        trajectory=feature.values[:, TRAJECTORY],
        directions=direction(velocity, 0.10).astype("f4"),
        arc=arcs.astype("f4"),
        temporal=feature.values[:, RHYTHM],
        velocity=velocity.astype("f4"),
        acceleration=acceleration.astype("f4"),
        jerk=jerk.astype("f4"),
        manifest=np.asarray(json.dumps(manifest, ensure_ascii=False)),
        **flow_data,
    )


def masked_mean(values, minimum=1):
    valid = np.isfinite(values)
    count = valid.sum(axis=-1)
    return np.divide(
        np.where(valid, values, 0).sum(axis=-1),
        count,
        out=np.full(count.shape, np.nan),
        where=count >= minimum,
    )


def combine(*parts):
    return masked_mean(np.stack(parts, axis=-1))


def vector_error(a, b):
    cosine = np.sum(a * b, axis=-1)
    return masked_mean((1 - np.clip(cosine, -1, 1)) / 2)


def distances(user, ref, i, j, scales, common, channels):
    def rms(key, scale):
        delta = (user[key][i] - ref[key][j]) / scale
        return np.sqrt(
            masked_mean(delta**2, max(1, int(np.ceil(delta.shape[-1] * common))))
        )

    geom = rms("geometry", scales["geometry"])
    geometry = combine(
        geom, vector_error(user["bones"][i], ref["bones"][j]), rms("proportions", 0.5)
    )
    geometry = np.where(np.isfinite(geom), geometry, np.nan)
    result = {"geometry": geometry}
    if "trajectory" not in channels:
        return result
    position = rms("trajectory", scales["trajectory"])
    arc_error = masked_mean(
        abs(user["arc"][i] - ref["arc"][j]) / np.maximum(1.0, ref["arc"][j])
    )
    path = combine(
        position, vector_error(user["directions"][i], ref["directions"][j]), arc_error
    )
    path = np.where(np.isfinite(position), path, np.nan)
    rhythm = rms("temporal", scales["rhythm"])
    result.update(trajectory=path, rhythm=rhythm)
    if "flow" not in channels:
        return result
    a, b = user["flow"][i], ref["flow"][j]
    # Clip-relative energy is invariant to a uniform tempo change.
    energy = masked_mean(abs(a[..., :3] - b[..., :3]))
    hist = 0.5 * np.abs(a[..., 4:] - b[..., 4:]).sum(axis=-1)
    trend = np.abs(a[..., 3] - b[..., 3])
    regional = combine(energy, hist, trend)
    regional = np.where(np.isfinite(energy), regional, np.nan)
    motion = masked_mean(regional, int(np.ceil(flow.CELLS * common)))
    result["flow"] = motion
    if "rgb" in channels:
        result["rgb"] = (
            1 - np.clip((user["rgb"][i] * ref["rgb"][j]).sum(axis=-1), -1, 1)
        ) / 2
    return result


def prepare(pack):
    values = pack["flow"].copy()
    speed = values[:, :, 2]
    finite = speed[np.isfinite(speed)]
    if finite.size:
        values[:, :, :3] /= max(0.1, float(np.quantile(finite, 0.75)))
    change = np.abs(values[:, :, 3])
    change = change[np.isfinite(change)]
    if change.size:
        values[:, :, 3] /= max(1.0, float(np.quantile(change, 0.75)))
    return {**pack, "flow": values}


def scales_for(cfg, profile):
    settings = getattr(cfg, profile)
    return {
        key: np.asarray([settings[METRICS[i].name].value for i in indices])
        for key, indices in (
            ("geometry", GEOMETRY),
            ("trajectory", TRAJECTORY),
            ("rhythm", RHYTHM),
        )
    }


def camera_moving(pack, cfg):
    return (
        features.longest_run(pack["camera_speed"] > CAMERA_LIMIT, pack["timestamps_ms"])
        >= cfg.sustained_ms
    )


def flow_events(errors, pair_errors, user, ref, path, cfg):
    """Use a lower exit threshold and merge only across observed frames."""
    intervals = []
    start = None
    for i, value in enumerate(np.r_[errors, np.nan]):
        if start is not None and (
            not np.isfinite(value) or value < 0.8 * cfg.event_ratio
        ):
            if (
                intervals
                and np.isfinite(errors[intervals[-1][1] : start]).all()
                and user.pts_ms[start] - user.pts_ms[intervals[-1][1] - 1]
                <= cfg.merge_ms
            ):
                intervals[-1][1] = i
            else:
                intervals.append([start, i])
            start = None
        if start is None and np.isfinite(value) and value >= cfg.event_ratio:
            start = i
    events = []
    ui, ri = path.T
    for a, b in intervals:
        if user.pts_ms[b - 1] - user.pts_ms[a] + 1000 / cfg.fps < cfg.event_ms:
            continue
        key = a + int(np.argmax(errors[a:b]))
        matches = np.flatnonzero((ui == key) & np.isfinite(pair_errors))
        witness = matches[np.argmin(abs(pair_errors[matches] - errors[key]))]
        j = int(ri[witness])
        mapped = ri[(ui >= a) & (ui < b)]
        events.append(
            {
                "metric": "flow_motion",
                "body_part": "flow",
                "rule_id": "flow/region-v1",
                "rule_version": VERSION,
                "feedback": "人体区域运动的方向或强度与参考片段有持续差异。",
                "start_ms": int(user.pts_ms[a]),
                "end_ms": int(user.pts_ms[b - 1]),
                "key_ms": int(user.pts_ms[key]),
                "reference_start_ms": int(ref.pts_ms[mapped[0]]),
                "reference_end_ms": int(ref.pts_ms[mapped[-1]]),
                "reference_key_ms": int(ref.pts_ms[j]),
                "frame": int(user.frame_index[key]),
                "reference_frame": int(ref.frame_index[j]),
                "observed": round(float(pair_errors[witness]), 3),
                "reference": 0,
                "unit": "归一化运动距离",
                "severity": "high" if errors[key] >= 1 else "moderate",
            }
        )
    return events


def assess(
    user,
    ref,
    upack,
    rpack,
    cfg,
    meta,
    refmeta,
    reviewed,
    baseline,
    get_path,
    *,
    profile=VERSION,
):
    weights = STUDY_WEIGHTS[profile]
    dims = {key: None for key in weights}
    diagnostics = {
        "profile": profile,
        "calibration": "experimental",
        "weights": weights,
        "coverage": {key: None for key in weights},
        "reviewed": reviewed,
        "phases": [],
        "baseline_score": baseline.get("score"),
        "baseline_subscores": baseline.get("subscores", {}),
    }
    result = {
        "score_status": "not_scorable",
        "assessment_status": "INSUFFICIENT_DATA",
        "score": None,
        "subscores": dims,
        "events": [],
        "quality": {
            "valid_coverage": user.coverage if user else 0,
            "comparable": False,
        },
        "motion": diagnostics,
        "reason": None,
    }
    tai = baseline.get("taichi", {})
    if tai:
        diagnostics.update(skeleton_segments=tai.get("assessed_segments"), interruptions=tai.get("interruptions", []),
                           reference_coverage=tai.get("reference_coverage"), taichi_phases=tai.get("phases", []),
                           phase_source=tai.get("phase_source"))

    def reject(reason, status="INSUFFICIENT_DATA"):
        result.update(reason=reason, assessment_status=status)
        return result

    if (any(meta[k] != refmeta[k] for k in ("view", "side")) or
            (meta["action_id"] != refmeta["action_id"] and
             not (tai and meta["action_id"] in refmeta.get("phase_names", [])))):
        return reject("动作、视角或方向与参考模板不一致", "INCOMPARABLE")
    if user is None or ref is None or upack is None or rpack is None:
        return reject("缺少同版本特征包或可用人体尺度，请检查视频或重建参考模板")
    manifests = [json.loads(str(pack["manifest"])) for pack in (upack, rpack)]
    if manifests[0]["signature"] != manifests[1]["signature"] or any(
        m["profile"] != VERSION for m in manifests
    ):
        return reject("参考与练习特征包版本不兼容，请重建参考模板")
    for label, feat, pack in (("练习", user, upack), ("参考", ref, rpack)):
        if (
            features.longest_run(pack["flags"] == 2, pack["pose_timestamps_ms"])
            >= cfg.sustained_ms
        ):
            return reject(label + "片段持续出现多个候选人体", "INCOMPARABLE")
        if not feat.track_ok or (pack["flags"] == 3).any():
            return reject(label + "片段的单人跟踪不连续，请检查骨架观测区间")
        if feat.coverage < cfg.coverage_min:
            return reject(label + "片段的关节有效覆盖不足")
        if "flow" in weights and camera_moving(pack, cfg):
            return reject(label + "片段检测到持续相机运动", "INCOMPARABLE")
    if abs(user.facing - ref.facing) > 0.65 or (
        abs(ref.facing) > 0.24 and user.facing * ref.facing < 0
    ):
        return reject("练习与参考的朝向不一致", "INCOMPARABLE")
    if "complete" in tai and (not tai["complete"] or baseline.get("score") is None):
        # A full-length multichannel DTW path cannot establish missing Tai Chi stages.
        result.update(score_status=baseline["score_status"], events=baseline.get("events", []))
        result["quality"]["comparable"] = baseline["quality"]["comparable"]
        return reject(baseline["reason"], "PARTIAL" if baseline["score_status"] == "partial" else "INSUFFICIENT_DATA")
    markers = refmeta["phase_ms"]
    if any(not ref.pts_ms[0] <= t <= ref.pts_ms[-1] for t in markers):
        return reject("标记阶段在有效参考片段之外")
    user_data, ref_data = (
        (prepare(upack), prepare(rpack)) if "flow" in weights else (upack, rpack)
    )
    align_scales = scales_for(cfg, "alignment_scales")
    local_weights = np.asarray(list(weights.values()))

    def local(i, j):
        parts = distances(
            user_data, ref_data, i, j, align_scales, cfg.common_min, weights
        )
        values = np.stack([parts[k] for k in weights], axis=-1)
        valid = np.isfinite(values)
        mass = valid @ local_weights
        return np.divide(
            np.where(valid, values, 0) @ local_weights,
            mass,
            out=np.full(len(j), np.inf),
            where=(mass > 0) & np.isfinite(parts["geometry"]),
        )

    try:
        path, distance = get_path(channel_cost=local)
    except Uncomparable as exc:
        return reject(str(exc), getattr(exc, "status", "INSUFFICIENT_DATA"))
    ui, ri = path.T
    diagnostics.update(alignment_distance=distance, path_length=len(path))
    parts = distances(
        user_data,
        ref_data,
        ui,
        ri,
        scales_for(cfg, "tolerances"),
        cfg.common_min,
        weights,
    )
    region_events = []
    ref_edges = np.unique([ref.pts_ms[0], *markers, ref.pts_ms[-1]])
    diagnostics["phase_source"] = "marked" if markers else "reference_progress"
    if not markers:
        span = ref.pts_ms[-1] - ref.pts_ms[0]
        ref_edges = (
            np.linspace(
                ref.pts_ms[0],
                ref.pts_ms[-1],
                1 + min(32, max(1, int(np.ceil(span / 15000)))),
            )
            .round()
            .astype(int)
        )
    time_map = np.bincount(ri, weights=user.pts_ms[ui]) / np.bincount(ri)
    user_edges = np.rint(np.interp(ref_edges, ref.pts_ms, time_map)).astype(np.int64)
    user_edges[0], user_edges[-1] = user.pts_ms[[0, -1]]
    relative = np.diff(user_edges) / (user_edges[-1] - user_edges[0])
    expected = np.diff(ref_edges) / (ref_edges[-1] - ref_edges[0])
    for k, ratio in enumerate(relative / expected):
        diagnostics["phases"].append(
            {
                "index": k + 1,
                "start_ms": int(user_edges[k]),
                "end_ms": int(user_edges[k + 1]),
                "reference_start_ms": int(ref_edges[k]),
                "reference_end_ms": int(ref_edges[k + 1]),
                "relative_duration_ratio": round(float(ratio), 3),
            }
        )
    for key, pair_errors in parts.items():
        good = np.isfinite(pair_errors)
        counts = np.bincount(ui[good], minlength=len(user.pts_ms))
        frame_errors = np.divide(
            np.bincount(ui[good], weights=pair_errors[good], minlength=len(counts)),
            counts,
            out=np.full(len(counts), np.nan),
            where=counts > 0,
        )
        coverage = float((counts > 0).mean())
        diagnostics["coverage"][key] = coverage
        if key == "flow":
            region_events = flow_events(frame_errors, pair_errors, user, ref, path, cfg)
            for event in region_events:
                row = np.searchsorted(user.pts_ms, event["key_ms"])
                col = np.searchsorted(ref.pts_ms, event["reference_key_ms"])
                event["confidence"] = float(
                    np.mean(upack["flow_valid"][row] & rpack["flow_valid"][col])
                )
        if coverage < cfg.coverage_min:
            continue
        vals = np.sort(frame_errors[np.isfinite(frame_errors)])
        trim = int(cfg.trim * len(vals))
        error = float(vals[trim : len(vals) - trim].mean())
        if key == "rhythm" and len(expected) > 1:
            error = (error + sum(expected * np.abs(relative / expected - 1))) / 2
        dims[key] = scoring.rounded(100 * np.clip(1 - error, 0, 1))
    # Corrections describe measurements on this same path and do not deduct again.
    errors, matched, confidence = scoring.matched(user, ref, path)
    if profile == "A":
        errors[:, [i for i in range(len(METRICS)) if i not in GEOMETRY]] = np.nan
    result["events"] = sorted(
        scoring.events(user, ref, path, errors, matched, confidence, cfg)
        + region_events,
        key=lambda e: (e["start_ms"], e["metric"]),
    )
    for event in result["events"]:
        event["phase_id"] = (
            int(
                np.searchsorted(
                    ref_edges[1:-1], event["reference_key_ms"], side="right"
                )
            )
            + 1
        )
        event.setdefault("rule_id", event["metric"] + "/threshold-v1")
        event["action_id"] = refmeta["action_id"]
        event["phase_source"] = diagnostics["phase_source"]
    result["quality"]["comparable"] = True
    missing = [k for k, v in dims.items() if v is None]
    if missing or not reviewed:
        any_valid = any(v is not None for v in dims.values())
        result.update(
            score_status="partial" if any_valid else "not_scorable",
            assessment_status="PARTIAL" if any_valid else "INSUFFICIENT_DATA",
            reason="；".join(
                filter(
                    None,
                    [
                        "参考模板待审核" if not reviewed else None,
                        "缺少可靠分项：" + "、".join(NAMES[k] for k in missing)
                        if missing
                        else None,
                    ],
                )
            ),
        )
    else:
        result.update(
            score_status="scored",
            assessment_status="SCORED",
            score=scoring.total(dims, weights),
        )
    return result
