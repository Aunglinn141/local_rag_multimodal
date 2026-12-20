"""Visible, reference-relative checks for the two pilot forms."""

import numpy as np

from .schema import METRICS

INDEX = {metric.name: i for i, metric in enumerate(METRICS)}
CHECKS = {
    "手挥琵琶": (
        (
            "pipa_hands",
            "合手位置与双肘开合",
            ("wrist_dx", "wrist_dy", "left_elbow", "right_elbow"),
        ),
        ("pipa_step", "跟步后的双脚位置", ("ankle_dx", "ankle_dy")),
    ),
    "云手": (
        (
            "cloud_hands",
            "双手交替与横移",
            ("wrist_dy", "left_wrist_x", "right_wrist_x"),
        ),
        ("cloud_step", "横向开收步", ("ankle_dx", "stance")),
    ),
}
LANDMARKS = {
    "left_elbow": ("left_elbow", "左肘角度", ("left_elbow",)),
    "right_elbow": ("right_elbow", "右肘角度", ("right_elbow",)),
    "left_wrist_x": ("left_wrist", "左腕水平位置", ("trajectory_left_wrist_x",)),
    "right_wrist_x": ("right_wrist", "右腕水平位置", ("trajectory_right_wrist_x",)),
    "wrist_dy": (
        "upper",
        "左腕相对右腕的垂直位置",
        ("trajectory_left_wrist_y", "trajectory_right_wrist_y"),
    ),
    "wrist_dx": (
        "upper",
        "左腕相对右腕的水平位置",
        ("trajectory_left_wrist_x", "trajectory_right_wrist_x"),
    ),
    "ankle_dx": (
        "lower",
        "左踝相对右踝的水平位置",
        ("trajectory_left_ankle_x", "trajectory_right_ankle_x"),
    ),
    "ankle_dy": (
        "lower",
        "左踝相对右踝的垂直位置",
        ("trajectory_left_ankle_y", "trajectory_right_ankle_y"),
    ),
    "stance": ("lower", "双踝间距", ("stance",)),
}


def pilot(name):
    forms = [form for form in CHECKS if form in (name or "")]
    return forms[0] if len(forms) == 1 else None


def signals(feature, cfg, tracked=None):
    def column(name):
        i = INDEX[name]
        visible = feature.confidence[:, i] >= cfg.confidence_min
        if tracked is not None:
            visible &= tracked
        return np.where(visible, feature.values[:, i], np.nan)

    values = {k: column(k) for k in ("left_elbow", "right_elbow", "stance")}
    for joint in ("wrist", "ankle"):
        for axis in ("x", "y"):
            left = column(f"trajectory_left_{joint}_{axis}")
            right = column(f"trajectory_right_{joint}_{axis}")
            values[f"{joint}_d{axis}"] = left - right
            if joint == "wrist" and axis == "x":
                values.update(left_wrist_x=left, right_wrist_x=right)
    values["hand_gap"] = np.hypot(values["wrist_dx"], values["wrist_dy"])
    return values


def posture_check(keys, user, ref, rows, ref_ix, visible, pts, cfg):
    # Each component is measured at the same point in the demonstrated movement.
    # The strongest discrepancy sustained for event_ms carries half the penalty.
    tolerances = [
        np.mean([cfg.tolerances[m].value for m in LANDMARKS[k][2]]) for k in keys
    ]
    difference = np.column_stack([user[k][rows] - ref[k][ref_ix[rows]] for k in keys])
    good = visible[rows] & np.isfinite(difference).all(axis=1)
    coverage = float(good.mean()) if len(rows) else 0.0
    result = {"coverage": coverage, "score": None, "status": "insufficient_visibility"}
    if coverage < cfg.common_min or good.sum() < 3:
        return result
    loss = np.max(np.clip(abs(difference) / tolerances, 0, 1), axis=1)
    times = pts[rows]
    # Search only contiguous visible windows, including at a change of phase.
    starts = np.arange(len(rows))
    stops = np.searchsorted(times, times + cfg.event_ms - 1000 / cfg.fps, side="left")
    inside = stops < len(rows)
    starts, stops = starts[inside], stops[inside]
    bad = np.r_[0, np.cumsum(~good)]
    gaps = np.r_[0, np.cumsum((np.diff(rows) != 1) | (np.diff(times) > cfg.gap_ms))]
    windows = (
        (bad[stops + 1] == bad[starts])
        & (stops > starts)
        & (gaps[stops] == gaps[starts])
    )
    starts, stops = starts[windows], stops[windows]
    mean = float(loss[good].mean())
    peak = mean
    if len(starts):
        prefix = np.r_[0.0, np.cumsum(np.where(good, loss, 0.0))]
        means = (prefix[stops + 1] - prefix[starts]) / (stops - starts + 1)
        best = int(np.argmax(means))
        peak = float(means[best])
        a, b = starts[best], stops[best]
        if peak > 0:
            result["review_interval_ms"] = [int(times[a]), int(times[b])]
        if peak >= cfg.event_ratio:
            result["interval_ms"] = result["review_interval_ms"]
            sample = int(a + loss[a : b + 1].argmax())
            row = rows[sample]
            deviations = abs(difference[sample]) / tolerances
            column = int(np.argmax(deviations))
            key = keys[column]
            result["severity"] = "high" if deviations[column] >= 1 else "moderate"
            result["reference_frame_index"] = int(ref_ix[row])
            result["key_ms"] = int(times[sample])
            result["measurement"] = {
                "metric": key,
                "observed": round(float(user[key][row]), 3),
                "reference": round(float(ref[key][ref_ix[row]]), 3),
                "unit": "deg" if key.endswith("elbow") else "torso",
            }
    result.update(
        status="scored", score=round(100 * (1 - (mean + max(mean, peak)) / 2), 1)
    )
    return result


def crossing(values, times, low, high, direction):
    """Midpoint of the first traversal confirmed at both sides of a hysteresis band."""
    v = values if direction == 1 else -values
    lo, hi = (low, high) if direction == 1 else (-high, -low)
    armed = False
    middle = None
    for value, t in zip(v, times):
        if not np.isfinite(value):
            armed, middle = False, None
        elif value <= lo:
            armed, middle = True, None
        elif armed:
            if middle is None and value >= (lo + hi) / 2:
                middle = int(t)
            if value >= hi:
                return middle
    return None


def reference_transition(values, times, minimum, signs, swap=False):
    lo, hi = np.nanquantile(values, [0.2, 0.8])
    if hi - lo < minimum or (swap and not lo < 0 < hi):
        return None
    matches = []
    for sign in signs:
        when = crossing(values, times, lo, hi, sign)
        if when is not None:
            matches.append((when, sign))
    if matches:
        when, sign = min(matches)
        return when, lo, hi, sign
    return None


def coordination(
    form, user, ref, rows, reference_rows, visible, pts, ref_pts, complete, cfg
):
    hand = "hand_gap" if form == "手挥琵琶" else "wrist_dy"
    keys = ("stance", hand)
    good = visible[rows] & np.logical_and.reduce(
        [np.isfinite(user[k][rows]) for k in keys]
    )
    item = {
        "id": "step_hand_timing",
        "label": "跟步与合手时序" if form == "手挥琵琶" else "开收步与换手时序",
        "coverage": float(good.mean()) if len(good) else 0.0,
        "score": None,
    }
    if len(reference_rows) < 3 or not all(
        np.isfinite(ref[k][reference_rows]).mean() >= cfg.coverage_min for k in keys
    ):
        return dict(item, status="reference_visibility")
    rt = ref_pts[reference_rows]
    transitions = [
        reference_transition(
            ref[k][reference_rows],
            rt,
            cfg.tolerances["stance"].value / 2,
            (-1,) if k == "hand_gap" else (-1, 1),
            swap=k == "wrist_dy",
        )
        for k in keys
    ]
    if any(event is None for event in transitions):
        if any(not np.isfinite(ref[k][reference_rows]).all() for k in keys):
            return dict(item, status="reference_visibility")
        return dict(item, status="no_reference_transition")
    if not complete:
        return dict(item, status="partial_phase")
    if len(rows) < 3 or good.mean() < cfg.coverage_min:
        return dict(item, status="insufficient_visibility")
    times = pts[rows]
    events = [
        crossing(np.where(good, user[k][rows], np.nan), times, *event[1:])
        for k, event in zip(keys, transitions)
    ]
    if any(t is None for t in events):
        if not good.all():
            return dict(item, status="insufficient_visibility")
        return dict(item, status="missing_transition", score=0.0)
    delay = events[1] - events[0]
    ref_delay = transitions[1][0] - transitions[0][0]
    error = abs(
        delay / max(1, times[-1] - times[0]) - ref_delay / max(1, rt[-1] - rt[0])
    )
    return dict(
        item,
        status="scored",
        score=round(100 * max(0.0, 1 - error / cfg.progress_window), 1),
        hand_ms=events[1],
        step_ms=events[0],
        lag_ms=delay,
        reference_lag_ms=ref_delay,
    )


def assess(
    form, user, ref, rows, reference_rows, ref_ix, matched, pts, ref_pts, complete, cfg
):
    checks = []
    for key, label, columns in CHECKS[form]:
        item = posture_check(columns, user, ref, rows, ref_ix, matched, pts, cfg)
        reference_index = item.pop("reference_frame_index", None)
        if reference_index is not None:
            item["reference_ms"] = int(ref_pts[reference_index])
        checks.append(dict(id=key, label=label, **item))
    checks.append(
        coordination(
            form, user, ref, rows, reference_rows, matched, pts, ref_pts, complete, cfg
        )
    )
    return checks


def deviation(check, phase, feature, reference, ref_ix, phase_source):
    measure = check["measurement"]
    part, label, columns = LANDMARKS[measure["metric"]]
    a, j, b = np.searchsorted(
        feature.pts_ms,
        [check["interval_ms"][0], check["key_ms"], check["interval_ms"][1]],
    )
    k = ref_ix[j]
    metrics = [INDEX[m] for m in columns]
    confidence = np.minimum(
        feature.confidence[j, metrics], reference.confidence[k, metrics]
    ).min()
    larger = measure["observed"] > measure["reference"]
    if measure["metric"].endswith("_dy"):
        # In image coordinates a larger vertical coordinate lies lower.
        direction = "偏下" if larger else "偏上"
    elif measure["metric"].endswith(("_dx", "_x")):
        direction = "偏向画面右侧" if larger else "偏向画面左侧"
    else:
        direction = "偏大" if larger else "偏小"
    return dict(
        **measure,
        start_ms=int(feature.pts_ms[a]),
        end_ms=int(feature.pts_ms[b]),
        key_ms=check["key_ms"],
        reference_start_ms=int(reference.pts_ms[ref_ix[a]]),
        reference_end_ms=int(reference.pts_ms[ref_ix[b]]),
        reference_key_ms=int(reference.pts_ms[k]),
        frame=int(feature.frame_index[j]),
        reference_frame=int(reference.frame_index[k]),
        body_part=part,
        confidence=round(float(confidence), 2),
        rule_id=check["id"],
        phase_id=phase["index"],
        phase_source=phase_source,
        action_id=phase["name"],
        feedback=f"{phase['name']} · {check['label']}，{label}比对应示范{direction}",
        severity=check["severity"],
    )
