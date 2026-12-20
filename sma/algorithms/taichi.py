"""Ordered reference-progress matching for a single Tai Chi form or routine."""

from collections import deque
import re
import warnings

import numpy as np

from . import features, scoring, taichi_forms
from .schema import GROUPS, JOINTS, METRICS, Pose, Uncomparable


VERSION = "taichi-skeleton-phase-2"
FRAME_PAIR_VERSION = "paired-frames-1"
DEFINITION = "太极评分按可见骨架定位练习在参考中的区间。整套分要求各阶段都有观测证据，片段分只涵盖实际匹配到的动作。"
STAGES = dict(
    taichi=VERSION,
    alignment="ordered-reference-bins@" + VERSION,
    scoring="skeleton-and-phase@" + VERSION,
    correction="sustained-deviation@" + VERSION,
)
TRACK = {
    1: "未获得稳定的人体骨架",
    2: "检测器返回多个候选人体",
    3: "骨架中心位置跳变，跟踪暂时中断",
}
FORMS = (
    "起势",
    "起式",
    "收势",
    "收式",
    "野马分鬃",
    "白鹤亮翅",
    "搂膝拗步",
    "手挥琵琶",
    "倒卷肱",
    "揽雀尾",
    "单鞭",
    "云手",
    "高探马",
    "蹬脚",
    "双峰贯耳",
    "下势独立",
    "穿梭",
    "海底针",
    "闪通臂",
    "搬拦捶",
    "如封似闭",
    "十字手",
)
# Hip displacement depends on the origin of the clip. Wrist positions already
# occur in the trajectory group. Use the remaining features once each.
IDS = np.array(
    [
        i
        for i, m in enumerate(METRICS)
        if not m.name.startswith("upper_") and m.name not in ("hip_dx", "hip_dy")
    ]
)
CORE = np.array([METRICS[i].group != "smoothness" for i in IDS])


def applies(meta):
    mode = meta.get("exercise", "auto")
    name = meta["action_id"].casefold()
    return mode == "taichi" or (
        mode == "auto"
        and (
            any(
                s in name
                for s in ("太极", "太極", "tai chi", "taichi", "taiji", *FORMS)
            )
            or re.search(r"(?:\d+|[二十四八]+)\s*[式势]", name) is not None
        )
    )


def runs(values):
    if not len(values):
        return []
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return zip(edges[:-1], edges[1:])


def interruptions(pose):
    return [
        dict(
            start_ms=int(pose.pts_ms[a]),
            end_ms=int(pose.pts_ms[b - 1]),
            flag=int(pose.flags[a]),
            reason=TRACK[int(pose.flags[a])],
        )
        for a, b in runs(pose.flags)
        if pose.flags[a] in TRACK
    ]


def orientation(pose):
    xy = pose.xy
    length = np.linalg.norm(xy[:, :2].mean(axis=1) - xy[:, 6:8].mean(axis=1), axis=1)
    ok = pose.valid[:, [0, 1, 6, 7]].all(axis=1) & (pose.flags == 0) & (length > 2)
    return np.divide(
        xy[:, 0, 0] - xy[:, 1, 0], length, out=np.full(len(xy), np.nan), where=ok
    )


def compatible_facing(observed, expected):
    opposite = (
        (abs(observed) > 0.24) & (abs(expected) > 0.24) & (observed * expected < 0)
    )
    return (abs(observed - expected) <= 0.65) & ~opposite


def build(feature, markers, cfg, pose):
    pts = feature.pts_ms
    # Subsecond reference windows; keep memory bounded even for long uploads.
    step = max(300, int(np.ceil((pts[-1] - pts[0] + 1) / 1200)))
    blocks = (pts - pts[0]) // step
    t, frame, low, high, confidence, facing = [], [], [], [], [], []
    nearest = np.searchsorted(pose.frame_index, feature.frame_index).clip(
        0, len(pose.flags) - 1
    )
    headings = orientation(pose)[nearest]
    values = feature.values[:, IDS].copy()
    values[pose.flags[nearest] != 0] = np.nan
    for a, b in runs(blocks):
        mid = (a + b - 1) // 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanquantile(values[a:b], [0.15, 0.85], axis=0)
            facing.append(np.nanmedian(headings[a:b]))
        visible = np.isfinite(values[a:b]).mean(axis=0) >= 0.5
        lo[~visible] = hi[~visible] = np.nan
        t.append(pts[mid])
        frame.append(feature.frame_index[mid])
        low.append(lo)
        high.append(hi)
        confidence.append(np.median(feature.confidence[a:b, IDS], axis=0))
    if (
        len(t) < 2
        or np.count_nonzero(
            np.isfinite(np.asarray(low)[:, CORE]).mean(axis=1) >= cfg.common_min
        )
        < 2
    ):
        raise Uncomparable("参考片段中可用于太极阶段比对的骨架不足")
    start, end = int(pts[0]), int(pts[-1])
    marked = sorted({int(v) for v in markers if start < v < end})
    edges = (
        [start, *marked, end]
        if marked
        else np.linspace(
            start, end, 1 + min(32, max(1, int(np.ceil((end - start) / 15000))))
        ).astype(int)
    )
    return dict(
        times=np.asarray(t),
        frames=np.asarray(frame),
        low=np.array(low),
        high=np.array(high),
        confidence=np.array(confidence),
        facing=np.asarray(facing),
        tracked=pose.flags[nearest] == 0,
        boundaries=np.asarray(edges),
        marked=np.array(bool(marked)),
    )


def scales(cfg, name):
    return np.array([getattr(cfg, name)[METRICS[i].name].value for i in IDS])


def posture_distance(delta, cfg):
    # A visible mistake in one arm should be graded against its proper phase.
    # Limit the influence of its correlated angle and wrist coordinates on localisation.
    present = np.isfinite(delta)
    n = present.sum(axis=-1)
    squared = np.where(
        present, np.minimum(abs(delta), 2 * cfg.phase_limit) ** 2, np.inf
    )
    ordered = np.sort(squared, axis=-1)
    retained = np.maximum(1, np.ceil(0.8 * n).astype(int))
    central = (
        np.where(np.arange(delta.shape[-1]) < retained[..., None], ordered, 0).sum(
            axis=-1
        )
        / retained
    )
    mean = np.where(present, squared, 0).sum(axis=-1) / np.maximum(n, 1)
    return np.where(
        n >= cfg.common_min * delta.shape[-1],
        np.sqrt(0.9 * central + 0.1 * mean),
        np.inf,
    )


def costs(value, template, indices, scale, cfg, facing):
    low, high = template["low"][indices], template["high"][indices]
    delta = np.maximum(low - value, 0) + np.maximum(value - high, 0)
    core = delta[:, CORE] / scale[CORE]
    return np.where(
        compatible_facing(facing, template["facing"][indices]),
        posture_distance(core, cfg),
        np.inf,
    )


def align(values, pts, template, cfg, facing, allowed=None, *, with_witness=False):
    times = template["times"]
    # Subsequence alignment: entry and exit are inferred from posture. A clip's
    # duration does not establish that it traversed the whole reference.
    m = len(times)
    bin_ms = max(1, float(np.median(np.diff(times))))
    samples = max(2, int(np.ceil(2 * (pts[-1] - pts[0]) / bin_ms)) + 1)
    anchors = np.unique(
        np.rint(np.linspace(0, len(pts) - 1, min(len(pts), m, samples))).astype(int)
    )
    n = len(anchors)
    if n < 2:
        raise Uncomparable("练习片段缺少可区分的时序姿态")
    grid = np.arange(m)
    parent = np.zeros((n, m), np.int32)
    duration = max(1, float(np.median(np.diff(pts[anchors]))))
    dwell = min(n, max(2, int(np.ceil((1 + cfg.max_run) * bin_ms / duration))))
    best_run = np.zeros((n, m), np.int32)
    observations = np.empty((n, m), np.float32)
    alignment_scale = scales(cfg, "alignment_scales")
    prev = np.full((dwell, m), np.inf)
    for i, a in enumerate(anchors):
        c = costs(values[a], template, grid, alignment_scale, cfg, facing[a])
        local = np.minimum(c, 2 * cfg.phase_limit)
        if allowed is not None:
            local[~allowed] = np.inf
            c[~allowed] = np.inf
        observations[i] = c
        if i == 0:
            prev[0] = local
            continue
        nominal = (pts[a] - pts[anchors[i - 1]]) / bin_ms
        max_step = max(2, int(np.ceil(nominal * (1 + cfg.max_run))))
        # A weak transition cost breaks ties without forcing a particular tempo.
        # Keep distinct dwell states so a long practice cannot collapse onto a
        # few plausible reference poses. Entry and exit remain unconstrained.
        best_run[i - 1] = np.argmin(prev, axis=0)
        previous = prev[best_run[i - 1], grid]
        options = []
        for d in range(1, min(m - 1, max_step) + 1):
            options.append(
                np.r_[np.full(d, np.inf), previous[:-d]] + 0.02 * abs(d - nominal)
            )
        best = np.argmin(options, axis=0)
        parent[i] = grid - best - 1
        prev[1:] = prev[:-1] + local + 0.02 * nominal
        prev[0] = np.asarray(options)[best, grid] + local
    if not np.isfinite(prev).any():
        raise Uncomparable("可见练习无法在所选参考阶段内形成连续的姿态序列")
    run, end = np.unravel_index(np.argmin(prev), prev.shape)
    path = [end]
    for i in range(n - 1, 0, -1):
        if run:
            path.append(path[-1])
            run -= 1
        else:
            path.append(parent[i, path[-1]])
            run = best_run[i - 1, path[-1]]
    bins = np.array(path[::-1])
    mapping = np.rint(np.interp(pts, pts[anchors], bins)).astype(int)
    if not with_witness:
        return mapping
    # A path under an ordering constraint can pass straight through an omitted
    # stage. Credit it only where independent pose evidence also fits that location.
    cost = observations[np.arange(n), bins]
    # Repeated postures occur elsewhere in a long routine. A local witness must
    # distinguish its location from neighbouring phases on the ordered path.
    radius = max(2, int(np.ceil(m * cfg.progress_window)))
    best = np.array(
        [
            row[max(0, j - radius) : j + radius + 1].min()
            for row, j in zip(observations, bins)
        ]
    )
    confirmed = np.isfinite(cost) & (
        cost <= (1 + cfg.progress_window) * best + cfg.taichi_witness_margin
    )
    nearest = np.searchsorted((pts[anchors[:-1]] + pts[anchors[1:]]) / 2, pts)
    return mapping, confirmed[nearest]


def phase_coverage(template, path, matched, scale):
    """Measure supported reference time. Repeating a frame adds no coverage."""
    t, edges = template["times"], template["boundaries"]
    cells = np.r_[edges[0], (t[:-1] + t[1:]) / 2, edges[-1]]
    seen = np.zeros(len(t), bool)
    seen[path[matched]] = True
    result = []
    for left, right in zip(edges, edges[1:]):
        widths = np.maximum(
            0, np.minimum(cells[1:], right) - np.maximum(cells[:-1], left)
        )
        bins = np.flatnonzero(
            (t >= left) & (t < right if right != edges[-1] else t <= right)
        )
        witnessed, key_ms = False, None
        if len(bins):
            # Require evidence at entry, inside and at exit; a single visit or
            # a jump from start to finish cannot establish an entire phase.
            margin = min(len(bins), max(1, int(np.ceil(0.12 * len(bins)))))
            middle = bins[
                len(bins) // 3 : max(len(bins) // 3 + 1, (2 * len(bins) + 2) // 3)
            ]
            poses = (
                template["low"][bins][:, CORE] + template["high"][bins][:, CORE]
            ) / (2 * scale[CORE])
            # Interior posture furthest from a straight interpolation of the two ends.
            line = np.linspace(poses[0], poses[-1], len(bins))
            deviation = (poses - line)[middle - bins[0]]
            strength = np.nansum(deviation**2, axis=1) / np.maximum(
                1, np.isfinite(deviation).sum(axis=1)
            )
            key = middle[int(np.argmax(strength))]
            key_ms = int(t[key])
            near_key = bins[abs(bins - key) < max(1, margin)]
            witnessed = bool(
                seen[bins[:margin]].any()
                and seen[near_key].any()
                and seen[bins[-margin:]].any()
            )
        result.append((float(widths[seen].sum() / (right - left)), witnessed, key_ms))
    return result


def phase_names(meta, edges):
    names = meta.get("phase_names", [])
    if not names:
        return [None] * (len(edges) - 1)
    # Markers are in original-video time. Trimming an intro must not shift labels.
    return [
        names[i]
        for i in np.searchsorted(meta.get("phase_ms", []), (edges[1:] + edges[:-1]) / 2)
    ]


def reference_frames(values, path, template, reference, scale, cfg, *, restrict_to_phase):
    """Pick a real reference frame near each coarse bin using the same pose for every measurement."""
    centers = template["times"]
    # One neighbouring bin on either side covers quantisation at a bin boundary.
    cells = np.r_[
        reference.pts_ms[0], (centers[:-1] + centers[1:]) / 2, reference.pts_ms[-1] + 1
    ]
    edges = np.searchsorted(reference.pts_ms, cells)
    boundaries = template["boundaries"]
    bin_phase = np.searchsorted(boundaries[1:-1], centers, side="right")
    phase_edges = np.r_[
        0, np.searchsorted(reference.pts_ms, boundaries[1:-1]), len(reference.pts_ms)
    ]
    ref = reference.values[:, IDS[CORE]] / scale[CORE]
    ref[~template["tracked"]] = np.nan
    user = values[:, CORE] / scale[CORE]
    result = np.empty(len(path), int)
    for a, b in runs(path):
        j = path[a]
        start, stop = edges[max(0, j - 1)], edges[min(len(centers), j + 2)]
        if restrict_to_phase:
            stage = bin_phase[j]
            start = max(start, phase_edges[stage])
            stop = min(stop, phase_edges[stage + 1])
        diff = user[a:b, None, :] - ref[None, start:stop, :]
        cost = posture_distance(diff, cfg)
        nearest = np.abs(reference.pts_ms[start:stop] - centers[j])
        result[a:b] = start + np.where(
            np.isfinite(cost).any(axis=1),
            (cost + 1e-10 * nearest).argmin(axis=1),
            nearest.argmin(),
        )
    return np.maximum.accumulate(result)


def assess(
    feature,
    pose,
    template,
    cfg,
    meta,
    refmeta,
    reference,
    baseline,
    skeleton_scorer=scoring.score,
    *,
    target_phase=None,
    recognized=None,
):
    gaps = interruptions(pose)
    quality = dict(
        valid_coverage=feature.coverage if feature else 0.0, comparable=False
    )
    w = cfg.taichi_skeleton_weight
    info = dict(
        version=VERSION,
        phases=[],
        interruptions=gaps,
        matched_coverage=0.0,
        reference_coverage=0.0,
        complete=False,
        weights=dict(skeleton=w, phase=round(1 - w, 6)),
        form_weight=cfg.taichi_form_weight,
        whole_skeleton_score=None,
        skeleton_provider=cfg.scoring,
        whole_skeleton_events=[],
        assessed_segments=None,
    )
    report = dict(
        score_status="not_scorable",
        score=None,
        subscores={},
        events=[],
        quality=quality,
        taichi=info,
        reason=None,
    )
    named_clip = meta["action_id"] != refmeta["action_id"]
    if any(meta[k] != refmeta[k] for k in ("view", "side")) or (
        named_clip and meta["action_id"] not in refmeta.get("phase_names", [])
    ):
        report["reason"] = "练习声明的动作、视角或左右方向与太极参考版本不一致"
        return report
    if not feature or not template:
        report["reason"] = "片段缺少可供比对的太极姿态特征"
        return report
    t = feature.pts_ms
    values = feature.values[:, IDS].copy()
    nearest = np.searchsorted(pose.frame_index, feature.frame_index).clip(
        0, len(pose.flags) - 1
    )
    facing = orientation(pose)[nearest]
    values[pose.flags[nearest] != 0] = np.nan
    scale = scales(cfg, "alignment_scales")
    edges = template["boundaries"]
    names = phase_names(refmeta, edges)
    bin_phase = np.searchsorted(edges[1:-1], template["times"], side="right")
    allowed = None
    use_labels = bool(recognized and refmeta.get("phase_names") and template["marked"])
    if use_labels:
        positions = [s["phase"] for s in recognized if s["phase"] is not None]
        if not positions:
            report["reason"] = "同名招式缺少相邻动作，无法判断式序，请补录前后招式"
            return report
        allowed = (bin_phase >= min(positions) - 1) & (bin_phase <= max(positions) - 1)
    if named_clip or target_phase is not None:
        eligible = [
            (not named_clip or name == meta["action_id"])
            and (target_phase is None or index == target_phase)
            for index, name in enumerate(names, 1)
        ]
        allowed = np.array(eligible, dtype=bool)[bin_phase]
        if not allowed.any():
            report["reason"] = "所选招式在参考的有效区间内没有姿态记录"
            return report
    try:
        path, witnesses = align(
            values, t, template, cfg, facing, allowed, with_witness=True
        )
    except Uncomparable as exc:
        report["reason"] = str(exc)
        return report
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        def span(rows):
            return (
                np.diff(np.nanquantile(rows, [0.05, 0.95], axis=0), axis=0)[0] / scale
            )

        bins = np.unique(path)
        expected = span((template["low"][bins] + template["high"][bins]) / 2)
        observed = span(values)
    moving = CORE & (expected > 1.0) & np.isfinite(observed)
    if (
        len(bins) < 2
        or not np.any(observed[CORE] > 0.2)
        or (moving.any() and np.median(observed[moving] / expected[moving]) < 0.35)
    ):
        report["reason"] = "可见练习片段未呈现这段太极示范的主要动作幅度"
        return report
    ref_ix = reference_frames(
        values, path, template, reference, scale, cfg, restrict_to_phase=allowed is not None
    )
    # On a stage boundary the closest real pose can be in the adjacent stage.
    # Use its stage for measurement, without crediting a new coverage witness.
    phase = np.searchsorted(edges[1:-1], reference.pts_ms[ref_ix], side="right")
    cuts = np.r_[
        0, np.searchsorted(template["times"], edges[1:-1]), len(template["times"])
    ]
    lower, upper = cuts[phase], cuts[phase + 1] - 1
    refined = np.where(lower <= upper, np.clip(path, lower, upper), path)
    witnesses &= refined == path
    path = refined
    lo, hi = template["low"][path], template["high"][path]
    # Signed distance outside the observed range. Match confidence uses posture
    # rather than movement speed, which can differ between valid performances.
    delta = np.minimum(values - lo, 0) + np.maximum(values - hi, 0)
    core = delta[:, CORE] / scales(cfg, "alignment_scales")[CORE]
    common = np.isfinite(core).sum(axis=1)
    matched = (common >= cfg.common_min * core.shape[1]) & (
        np.nansum(core**2, axis=1) / np.maximum(1, common) <= cfg.phase_limit**2
    )
    orient_ok = compatible_facing(facing, template["facing"][path])
    matched &= orient_ok
    if allowed is not None:
        matched &= allowed[path]
    if use_labels:
        # The detailed scorer may tighten an interval, never fill a skipped
        # form or credit an ambiguous occurrence found by the recognizer.
        supported = np.zeros(len(t), bool)
        for segment in recognized:
            if segment["phase"] is not None:
                supported |= ((bin_phase[path] == segment["phase"] - 1)
                              & (t >= segment["start_ms"] - 200) & (t <= segment["end_ms"] + 200))
        matched &= supported
    info["orientation_excluded_frames"] = int(
        (np.isfinite(facing) & np.isfinite(template["facing"][path]) & ~orient_ok).sum()
    )
    delta[~matched] = np.nan
    fraction = float(matched.mean())
    info.update(
        matched_coverage=fraction,
        phase_source="marked" if template["marked"] else "reference_progress",
    )
    rt = template["times"][path]
    # The original scoring provider consumes the same 31 per-frame absolute
    # errors as the DTW route. Limit partial scores to supported phase matches.
    skeleton_errors = abs(feature.values - reference.values[ref_ix])
    skeleton_errors[~template["tracked"][ref_ix]] = np.nan
    phase = bin_phase[path]
    norm = delta / scales(cfg, "tolerances")
    coverage = phase_coverage(template, path, matched & witnesses, scale)
    info["reference_coverage"] = float(
        np.average([c[0] for c in coverage], weights=np.diff(edges))
    )

    def scores(rows):
        result = {}
        for g in GROUPS:
            x = norm[rows][:, [METRICS[i].group == g for i in IDS]]
            reliable = (
                np.isfinite(x).mean(axis=0) >= cfg.common_min
                if len(x)
                else np.zeros(x.shape[1], bool)
            )
            if reliable.any():
                penalty = np.nanmean(np.clip(abs(x[:, reliable]), 0, 1), axis=0).mean()
                result[g] = round(100 * (1 - float(penalty)), 1)
        return result

    def aggregate(parts):
        return round(
            sum(cfg.weights[g] * s for g, s in parts.items())
            / sum(cfg.weights[g] for g in parts),
            1,
        )

    def blend(skeleton, stage):
        return (
            round(skeleton * w + stage * info["weights"]["phase"], 1)
            if skeleton is not None and stage is not None
            else None
        )

    assessed = np.zeros(len(t), bool)
    located = np.zeros(len(t), bool)
    parent_form = taichi_forms.pilot(refmeta["action_id"])
    forms = [taichi_forms.pilot(name) or parent_form for name in names]
    if any(forms):
        user_signals = taichi_forms.signals(feature, cfg)
        ref_signals = taichi_forms.signals(reference, cfg, template["tracked"])
    reference_phase = np.searchsorted(edges[1:-1], reference.pts_ms, side="right")
    for j, (left, right) in enumerate(zip(edges, edges[1:])):
        rows = np.flatnonzero(phase == j)
        evidence = rows[matched[rows]]
        covered, witnessed, key_ms = coverage[j]
        supported = (
            len(evidence) >= 3
            and len(evidence) >= len(rows) * cfg.common_min
            and witnesses[evidence].mean() >= cfg.common_min
            and (
                len(np.unique(path[evidence])) >= 2
                or (witnessed and covered >= cfg.coverage_min)
            )
        )
        scored_rows = rows
        if not supported:
            # Retain independently located, contiguous excerpts, even if the
            # remainder of this phase cannot be located in a different performance.
            local = matched[rows] & witnesses[rows]
            clips = [
                rows[a:b]
                for a, b in runs(local)
                if local[a]
                and b - a >= 3
                and t[rows[b - 1]] - t[rows[a]] >= cfg.sustained_ms
                and path[rows[b - 1]] > path[rows[a]]
            ]
            scored_rows = evidence = np.concatenate(clips) if clips else rows[:0]
        enough = len(evidence) >= 3
        if enough:
            located[evidence] = True
        parts = scores(evidence) if enough else {}
        general = aggregate(parts) if parts else None
        stage = general
        complete = bool(supported and witnessed and covered >= cfg.coverage_min)
        checks = []
        form_score = None
        if forms[j] and enough:
            checks = taichi_forms.assess(
                forms[j],
                user_signals,
                ref_signals,
                scored_rows,
                np.flatnonzero(reference_phase == j),
                ref_ix,
                matched,
                t,
                reference.pts_ms,
                complete,
                cfg,
            )
            measurable = [c["score"] for c in checks if c["score"] is not None]
            if measurable and general is not None:
                form_score = round(sum(measurable) / len(measurable), 1)
                stage = round(
                    general * (1 - cfg.taichi_form_weight)
                    + form_score * cfg.taichi_form_weight,
                    1,
                )
        skeleton = skeleton_scorer(skeleton_errors[evidence], cfg)[1] if parts else None
        if parts and skeleton is not None:
            assessed[evidence] = True
        # Keep an actual aligned source-frame pair even when the demonstration is
        # followed closely and the phase has no deviation event to illustrate.
        seen = evidence[witnesses[evidence] & template["tracked"][ref_ix[evidence]]
                        & (reference_phase[ref_ix[evidence]] == j)]
        anchors = []
        if len(seen) and skeleton is not None and parts:
            for group in np.array_split(seen, min(3, len(seen))):
                distances = posture_distance(
                    (values[group][:, CORE] - reference.values[np.ix_(ref_ix[group], IDS[CORE])]) / scale[CORE], cfg)
                center = group[len(group) // 2]
                i = group[np.argmin(distances + 1e-10 * abs(t[group] - t[center]))]
                anchors.append(dict(frame=int(feature.frame_index[i]), reference_frame=int(reference.frame_index[ref_ix[i]])))
        info["phases"].append(
            dict(
                index=j + 1,
                name=names[j] or forms[j],
                reference_coverage=covered,
                reference_key_ms=key_ms,
                complete=complete,
                checks=checks,
                form_score=form_score,
                general_phase_score=general,
                reference_start_ms=int(left),
                reference_end_ms=int(right),
                start_ms=int(t[evidence[0]]) if len(evidence) else None,
                end_ms=int(t[evidence[-1]]) if len(evidence) else None,
                intervals_ms=[
                    [int(t[group[0]]), int(t[group[-1]])]
                    for group in np.split(
                        evidence, np.flatnonzero(np.diff(evidence) > 1) + 1
                    )
                    if len(group)
                ],
                score=blend(skeleton, stage),
                skeleton_score=skeleton,
                phase_score=stage,
                matched_frames=len(evidence),
                aligned_frames=anchors,
            )
        )
    quality["comparable"] = any(
        p["score"] is not None or p["form_score"] is not None for p in info["phases"]
    )
    info["complete"] = bool(
        not named_clip
        and (target_phase is None or len(names) == 1)
        and info["reference_coverage"] >= cfg.coverage_min
        and all(p["complete"] for p in info["phases"])
    )
    # The whole-sequence DTW is only meaningful once all phases have been located.
    if callable(baseline):
        baseline = baseline() if info["complete"] else {}
    if info["complete"] and baseline.get("score") is not None:
        info.update(
            whole_skeleton_score=baseline["score"],
            whole_skeleton_events=baseline.get("events", []),
        )
    parts = scores(assessed) if assessed.any() else {}
    if parts:
        subs, skeleton = skeleton_scorer(skeleton_errors[assessed], cfg)
        scored_phases = [p for p in info["phases"] if p["score"] is not None]
        stage = round(
            float(
                np.average(
                    [p["phase_score"] for p in scored_phases],
                    weights=[p["matched_frames"] for p in scored_phases],
                )
            ),
            1,
        )
        info["assessed_segments"] = dict(
            skeleton_score=skeleton,
            phase_score=stage,
            score=blend(skeleton, stage),
            coverage=float(assessed.mean()),
        )
        report["subscores"] = {g: blend(subs.get(g), parts.get(g)) for g in GROUPS}
    if (
        baseline.get("score") is not None
        and info["complete"]
        and fraction >= cfg.coverage_min
        and len(parts) == len(GROUPS)
        and all(p["score"] is not None for p in info["phases"])
        and all(
            c["status"] not in ("insufficient_visibility", "reference_visibility")
            for p in info["phases"]
            for c in p["checks"]
        )
    ):
        info["whole_phase_score"] = stage
        report.update(
            score_status="scored",
            score=blend(baseline["score"], stage),
            subscores={
                g: blend(baseline["subscores"].get(g), parts.get(g)) for g in GROUPS
            },
        )
    elif quality["comparable"]:
        report.update(
            score_status="partial",
            reason="仅评价有观测依据的参考片段，整套评分所需的阶段或关节证据不足",
        )
    else:
        report["reason"] = "练习与参考缺少持续、同阶段的姿态匹配证据"
    # One dominant, persistent cue per interval, with original timestamps on both videos.
    magnitude = np.where(np.isfinite(norm), abs(norm), 0)
    magnitude[~located] = 0
    top = magnitude.argmax(axis=1)
    direction = np.sign(np.nan_to_num(norm[np.arange(len(t)), top])).astype(int)
    labels = np.where(
        magnitude.max(axis=1) >= cfg.event_ratio, (top + 1) * direction, 0
    )
    for a, b in runs(labels):
        if not labels[a] or t[b - 1] - t[a] + 1000 / cfg.fps < cfg.event_ms:
            continue
        k = top[a]
        j = a + int(magnitude[a:b, k].argmax())
        idx = path[j]
        metric = METRICS[IDS[k]]
        bound = hi[j, k] if delta[j, k] > 0 else lo[j, k]
        report["events"].append(
            dict(
                start_ms=int(t[a]),
                end_ms=int(t[b - 1]),
                key_ms=int(t[j]),
                reference_start_ms=int(rt[a]),
                reference_end_ms=int(rt[b - 1]),
                reference_key_ms=int(rt[j]),
                frame=int(feature.frame_index[j]),
                reference_frame=int(template["frames"][idx]),
                observed=round(float(values[j, k]), 3),
                reference=round(float(bound), 3),
                unit=metric.unit,
                metric=metric.name,
                severity="high" if magnitude[j, k] >= 1 else "moderate",
                rule_version=VERSION,
                phase_id=int(phase[j]) + 1,
                phase_source=info["phase_source"],
                action_id=names[phase[j]] or refmeta["action_id"],
                rule_id=metric.name + "/threshold-v2",
                confidence=round(
                    float(
                        min(
                            feature.confidence[j, IDS[k]],
                            template["confidence"][idx, k],
                        )
                    ),
                    2,
                ),
                body_part=JOINTS[metric.joint]
                if metric.joint is not None
                else metric.group,
                feedback=f"第 {phase[j] + 1} 段 · {metric.label}{'高于' if delta[j, k] > 0 else '低于'}参考范围",
            )
        )
    for p in info["phases"]:
        for check in p["checks"]:
            if "measurement" not in check:
                continue
            cue = taichi_forms.deviation(
                check, p, feature, reference, ref_ix, info["phase_source"]
            )
            cue["rule_version"] = VERSION
            report["events"] = [
                e
                for e in report["events"]
                if not (
                    e["phase_id"] == cue["phase_id"]
                    and e["body_part"] == cue["body_part"]
                    and e["metric"] == cue["metric"]
                    and e["start_ms"] <= cue["end_ms"]
                    and cue["start_ms"] <= e["end_ms"]
                )
            ]
            report["events"].append(cue)
    report["events"].sort(key=lambda e: e["start_ms"])
    return report


class Follower:
    """Causal stage feedback. A bounded look-ahead prevents jumping between similar forms."""

    def __init__(self, template, cfg):
        self.template = template
        self.cfg = cfg
        self.history = deque(maxlen=36)
        self.last_t = self.last_match = self.candidate_since = None
        self.candidate = None
        self.index = 0
        self.credit = 600.0
        self.alignment_scale = scales(cfg, "alignment_scales")
        self.tolerance = scales(cfg, "tolerances")

    def update(self, t, xy, valid, confidence, flag):
        result = dict(
            mode="taichi",
            phase=None,
            cue=None,
            reference_ms=None,
            phase_index=None,
            frame_score=None,
        )
        if flag or (self.last_t is not None and t - self.last_t > self.cfg.gap_ms):
            self.history.clear()
            self.candidate = None
        dt = t - self.last_t if self.last_t is not None else 0
        self.last_t = t
        if flag:
            result["cue"] = TRACK.get(int(flag), "人体骨架不稳定")
            return result
        if self.template is None:
            result["phase"] = "骨架观测"
            return result
        self.history.append((t, xy, valid, confidence))
        while len(self.history) > 2 and self.history[0][0] < t - 850:
            self.history.popleft()
        ts, coords, mask, conf = map(np.asarray, zip(*self.history))
        pose = Pose(coords, conf, mask, ts, np.zeros(len(ts)), np.arange(len(ts)))
        try:
            sample = features.extract(pose, self.cfg)
        except Uncomparable:
            return result
        value = sample.values[-1, IDS]
        times = self.template["times"]
        self.credit = min(1600.0, self.credit + max(0, dt) * 2.8)
        hi = times.searchsorted(times[self.index] + self.credit, side="right")
        ix = np.arange(self.index, max(self.index + 1, hi))
        distance = costs(
            value,
            self.template,
            ix,
            self.alignment_scale,
            self.cfg,
            orientation(pose)[-1],
        )
        expected = times[self.index] + min(
            self.credit,
            max(0, t - (self.last_match if self.last_match is not None else t)),
        )
        j = int(np.argmin(distance + 0.00012 * abs(times[ix] - expected)))
        change = abs(sample.values[0, IDS] - value)[CORE] / self.alignment_scale[CORE]
        if np.isfinite(change).any() and np.nanmax(change) < 0.08:
            j = 0
        if distance[j] > self.cfg.phase_limit:
            self.candidate = None
            result["cue"] = "暂未匹配到当前参考阶段"
            return result
        idx = ix[j]
        if idx != self.index or self.last_match is None:
            self.last_match = t
        self.credit -= times[idx] - times[self.index]
        self.index = idx
        low, high = self.template["low"][idx], self.template["high"][idx]
        delta = (
            np.minimum(value - low, 0) + np.maximum(value - high, 0)
        ) / self.tolerance
        # Rhythm and speed need a longer offline observation window.
        delta[~CORE] = np.nan
        evidence = np.isfinite(delta)
        magnitude = np.where(evidence, abs(delta), 0.0)
        k = int(magnitude.argmax())
        candidate = (
            (k, int(np.sign(delta[k])))
            if magnitude[k] >= self.cfg.event_ratio
            else None
        )
        if candidate != self.candidate:
            self.candidate, self.candidate_since = candidate, t
        if candidate and t - self.candidate_since >= self.cfg.event_ms:
            result["cue"] = (
                METRICS[IDS[k]].label
                + ("高于" if delta[k] > 0 else "低于")
                + "参考范围"
            )
        stage = (
            int(
                np.searchsorted(
                    self.template["boundaries"][1:-1], times[idx], side="right"
                )
            )
            + 1
        )
        names = self.template.get("names")
        result.update(
            phase=names[stage - 1]
            if names and names[stage - 1]
            else f"参考第 {stage} 段",
            phase_index=stage,
            reference_ms=int(times[idx]),
            frame_score=round(100 * (1 - np.clip(magnitude[evidence], 0, 1).mean()), 1),
        )
        return result
