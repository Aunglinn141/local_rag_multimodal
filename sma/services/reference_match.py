"""Choose a compatible Tai Chi recording for subsequent full temporal assessment."""

import json
from itertools import groupby
from pathlib import Path
import time

import numpy as np

from ..algorithms import recognition, taichi
from ..algorithms.segments import action_slice
from ..algorithms.limbs import directions, similarities
from ..algorithms.schema import Pose, Uncomparable
from ..settings import Settings, digest
from ..storage import encode
from .jobs import Problem, USABLE_REFERENCES
from .pipeline import keys, selection_key_for
from .posture import still_pose


def ordered_similarity(query, reference):
    """Best in-order subset of the overview poses. Skipped or occluded poses earn no credit."""
    limbs = directions(reference.xy, reference.valid)
    facing = taichi.orientation(reference)
    best = np.zeros(len(limbs) + 1)
    for subject, heading in zip(directions(query.xy, query.valid), taichi.orientation(query)):
        scores, visible = similarities(subject, limbs)
        ok = ((reference.flags == 0) & taichi.compatible_facing(heading, facing)
              & (visible[:, :4].sum(axis=1) >= 2) & (visible[:, 4:].sum(axis=1) >= 2)
              & (visible.sum(axis=1) >= 6))
        # Reward similar limb directions across the body. A static resemblance here
        # only nominates a template. The scorer still has to locate a sustained interval.
        credit = np.where(ok, np.maximum(0, scores - .75) * visible.mean(axis=1), 0)
        best[1:] = np.maximum.accumulate(np.maximum(best[1:], best[:-1] + credit))
    return float(best[-1])


def candidate_references(jobs, cfg, tasks=None):
    """Keep one compatible version per recording and interval, preferring named chapters."""
    rows = jobs.store.rows("""SELECT r.*,m.sha FROM reference r JOIN media m ON m.id=r.media
                              WHERE r.status IN (?,?) ORDER BY r.version DESC,r.id""", USABLE_REFERENCES)
    candidates = {}
    for row in rows:
        if tasks is not None and row["task"] not in tasks:
            continue
        meta, quality = json.loads(row["meta"]), json.loads(row["quality"] or "{}")
        if not taichi.applies(meta) or quality.get("scoring_reason") or not row["artifact"]:
            continue
        if not Path(row["artifact"]).is_file() or not jobs.store.media_path(row["owner"], row["media"]).is_file():
            continue
        try:
            overrides = meta.get("overrides") or {}
            effective = jobs.reference_config(row, Settings.model_validate(cfg.model_dump() | overrides) if overrides else cfg)
        except Problem:
            continue
        span = quality.get("action_segment") or [meta["start_ms"], meta["end_ms"]]
        key = row["sha"], tuple(span), row["signature"]
        priority = bool(meta.get("phase_names")), row["status"] == "published", row["version"]
        if key not in candidates or priority > candidates[key][0]:
            candidates[key] = priority, row, meta, effective, span
    return list(candidates.values())


def sequence_labels(record, declaration):
    names = (s["name"] for s in record["segments"] if s["name"])
    return tuple(label for label, _ in groupby(names)) or (declaration["action_id"],)


def select_recording(jobs, task, args, cfg, tick):
    """Resolve a queued video against only the references present at submission."""
    pipeline, store = jobs.pipeline, jobs.store
    media = store.one("SELECT * FROM media WHERE id=?", (args["media_id"],))
    clip = [args["meta"]["start_ms"], args["meta"]["end_ms"]]
    cache = {}
    pose, signature, identity = pipeline.observe(
        task, cfg, media, json.loads(media["meta"]), clip, selection_key_for(args, clip),
        args["auto_segment"], tick, cache,
    )
    candidates = [item for item in candidate_references(jobs, cfg, set(args["candidates"]))
                  if keys(item[3], jobs.registry.versions(item[3]), identity)[1] == item[1]["signature"]]
    if not candidates:
        return cfg, None, "入队时的示范已停用或不兼容，请重新选择示范"
    span = clip
    if args["auto_segment"]:
        try:
            region = action_slice(pose)
            span = [int(pose.pts_ms[region.start]), int(pose.pts_ms[region.stop - 1])]
        except Uncomparable:
            pass
    query = recognition.describe(pose, span)
    ranked = []
    for candidate in candidates:
        tick("识别招式与校验前后顺序", .61)
        priority, row, meta, effective, interval = candidate
        try:
            reference, _ = pipeline.archived_pose(row["task"], row["signature"], effective)
            result = recognition.classify(query, recognition.describe(reference, interval), meta, interval)
        except (Uncomparable, OSError):
            continue
        if result:
            ranked.append((result["confidence"], priority, candidate, result))
    reason = "没有找到持续对应的招式，请核对示范、机位和全身可见性"
    if not ranked:
        for candidate in candidates:
            priority, row, meta, effective, interval = candidate
            visual = pipeline.visual_comparison(media, clip, row, pose, lambda: tick("比对画面运动", .62))
            if visual["score"] is None:
                reason = visual["reason"]
                continue
            strength = visual["score"] / 100 * float(np.sqrt(visual["coverage"]))
            if strength >= .60:
                result = dict(method="visual_motion", version=recognition.VERSION, confidence=round(strength, 4),
                              coverage=visual["coverage"], segments=[], labelled=False, visual=visual)
                ranked.append((strength, priority, candidate, result))
    if not ranked:
        return cfg, None, reason
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    strength, _, (_, ref, meta, effective, _), result = ranked[0]
    for other, _, (_, _, alternate, _, _), alternative in ranked[1:]:
        if strength - other > .035:
            break
        if sequence_labels(result, meta) != sequence_labels(alternative, alternate):
            return cfg, None, "多个不同招式的示范匹配程度接近，请指定示范后再评"
    # Pin the selected reference, processing parameters and evidence together.
    # Restarts and subsequent repeats must not silently switch to a newer version.
    args.update(ref=ref["id"], version=ref["version"], recognition=result)
    args["meta"].update({k: meta[k] for k in ("action_id", "view", "side")})
    args.pop("candidates")
    task["config"] = digest([effective.model_dump(), jobs.registry.versions(effective)])
    with store.transaction() as db:
        if not db.execute("SELECT 1 FROM reference WHERE task=? AND status IN (?,?)",
                          (ref["task"], *USABLE_REFERENCES)).fetchone():
            return cfg, None, "识别到的示范已停用，请重新选择"
        db.execute("INSERT OR IGNORE INTO config VALUES(?,?,?,0)",
                   (task["config"], encode(effective.model_dump()), time.time()))
        db.execute("UPDATE task SET payload=?,config=? WHERE id=?",
                   (encode(args), task["config"], task["id"]))
    observed = (pose, signature, identity, cache) if signature == ref["signature"] else None
    return effective, observed, None


def match_reference(jobs, sources):
    _, cfg = jobs.snapshot()
    candidates = candidate_references(jobs, cfg)
    if not candidates:
        return {"comparison": None, "reason": "目前没有可用的太极示范，暂时无法生成动作对照图。"}
    with jobs.policy.inference:
        identity = jobs.pipeline.load_model(cfg).identity
    compatible = [item for item in candidates
                  if keys(item[3], jobs.registry.versions(item[3]), identity)[1] == item[1]["signature"]]
    if not compatible:
        return {"comparison": None, "reason": "现有示范的骨架版本与当前模型不同，暂时无法生成对照图。"}
    if len(compatible) == 1:
        _, row, meta, _, _ = compatible[0]
    else:
        samples = [still_pose(jobs, cfg, source) for source in sources]
        xy, conf, valid, flags = map(np.asarray, zip(*samples))
        order = np.arange(len(samples))
        practice = Pose(xy, conf, valid, order, flags, order)
        ranked = []
        for priority, row, meta, effective, span in compatible:
            try:
                pose, _ = jobs.pipeline.archived_pose(row["task"], row["signature"], effective)
            except (Uncomparable, OSError):
                continue
            indices = np.flatnonzero((pose.pts_ms >= span[0]) & (pose.pts_ms <= span[1]) & (pose.flags == 0))
            if not len(indices):
                continue
            indices = indices[::max(1, int(np.ceil(len(indices) / 1800)))]
            segment = Pose(**{field: getattr(pose, field)[indices] for field in Pose.__dataclass_fields__})
            ranked.append((ordered_similarity(practice, segment), priority, row, meta))
        if not ranked or max(item[0] for item in ranked) <= 0:
            return {"comparison": None, "reason": "没有找到朝向和手脚姿态都能对应的示范片段。"}
        _, _, row, meta = max(ranked, key=lambda item: item[:2])
    return {"comparison": dict(reference_id=row["id"], version=row["version"],
                               **{key: meta[key] for key in ("action_id", "view", "side")})}
