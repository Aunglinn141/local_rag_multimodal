from decimal import Decimal, ROUND_HALF_UP

import numpy as np

from .schema import GROUPS, JOINTS, METRICS


def rounded(value):
    return float(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def total(subscores, weights):
    if any(subscores[g] is None for g in weights):
        return None
    pairs = [(Decimal(str(subscores[g])), Decimal(str(w))) for g, w in weights.items()]
    value = sum(s * w for s, w in pairs) / sum(w for _, w in pairs)
    return rounded(value)


def matched(user, ref, path):
    ui, ri = path.T
    a, b = user.values[ui], ref.values[ri]
    good = np.isfinite(a) & np.isfinite(b)
    n = len(user.pts_ms)

    def aggregate(values):
        sums = np.zeros((n, values.shape[1]))
        np.add.at(sums, ui, np.where(good, values, 0.0))
        return np.divide(sums, count, out=np.full_like(sums, np.nan), where=count > 0)

    count = np.zeros((n, a.shape[1]))
    np.add.at(count, ui, good)
    return (
        aggregate(np.abs(a - b)),
        aggregate(b),
        aggregate(np.minimum(user.confidence[ui], ref.confidence[ri])),
    )


def score(errors, cfg):
    scores = {}
    for group in GROUPS:
        parts, weights = [], []
        insufficient = False
        for k, metric in enumerate(METRICS):
            if metric.group != group:
                continue
            spec = cfg.tolerances[metric.name]
            valid = errors[:, k][np.isfinite(errors[:, k])]
            if len(valid) < len(errors) * spec.coverage:
                # Foot tips are optional and may be occluded by footwear.
                insufficient |= metric.joint not in (12, 13)
                continue
            ordered = np.sort(valid) / spec.value
            trim = int(len(ordered) * cfg.trim)
            parts.append(ordered[trim : len(ordered) - trim].mean())
            weights.append(spec.weight)
        scores[group] = (
            None
            if insufficient or not parts
            else rounded(100 * np.clip(1 - np.average(parts, weights=weights), 0, 1))
        )
    return scores, total(scores, cfg.weights)


def events(user, ref, path, errors, reference_values, quality, cfg):
    result = []
    ui, ri = path.T
    for k, metric in enumerate(METRICS):
        ratio = errors[:, k] / cfg.tolerances[metric.name].value
        reliable = np.isfinite(ratio) & (quality[:, k] >= cfg.confidence_min)
        mask = (ratio >= cfg.event_ratio) & reliable
        if cfg.motion_profile == "multichannel_v1":
            direction = np.sign(user.values[:, k] - reference_values[:, k])
            hold = reliable & (ratio >= 0.8 * cfg.event_ratio)
            labels = np.where(hold, direction, 0)
            edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
            bounds = []
            for a, b in zip(edges, edges[1:]):
                entered = np.flatnonzero(mask[a:b])
                if labels[a] and len(entered):
                    bounds.append((a + entered[0], b))
        else:
            bounds = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        intervals = []
        for start, stop in bounds:
            if (
                intervals
                and user.pts_ms[start] - user.pts_ms[intervals[-1][1] - 1]
                <= cfg.merge_ms
                and np.isfinite(ratio[intervals[-1][1] : start]).all()
                and (
                    cfg.motion_profile != "multichannel_v1"
                    or (
                        reliable[intervals[-1][1] : start].all()
                        and (
                            direction[intervals[-1][1] - 1 : start + 1]
                            == direction[start]
                        ).all()
                    )
                )
            ):
                intervals[-1][1] = stop
            else:
                intervals.append([start, stop])
        for start, stop in intervals:
            times = user.pts_ms
            if times[stop - 1] - times[start] + 1000 / cfg.fps < cfg.event_ms:
                continue
            key = start + int(np.nanargmax(ratio[start:stop]))
            indices = ri[ui == key]
            # Select one real reference frame for the reported observation.
            effective = indices[np.isfinite(ref.values[indices, k])]
            idx = effective[
                np.argmin(np.abs(ref.values[effective, k] - reference_values[key, k]))
            ]
            observed, reference = user.values[key, k], ref.values[idx, k]
            mapped = ri[(ui >= start) & (ui < stop)]
            result.append(
                dict(
                    start_ms=int(times[start]),
                    end_ms=int(times[stop - 1]),
                    reference_start_ms=int(ref.pts_ms[mapped[0]]),
                    reference_end_ms=int(ref.pts_ms[mapped[-1]]),
                    key_ms=int(times[key]),
                    reference_key_ms=int(ref.pts_ms[idx]),
                    frame=int(user.frame_index[key]),
                    reference_frame=int(ref.frame_index[idx]),
                    body_part=JOINTS[metric.joint]
                    if metric.joint is not None
                    else metric.group,
                    metric=metric.name,
                    observed=round(float(observed), 3),
                    reference=round(float(reference), 3),
                    unit=metric.unit,
                    confidence=round(float(quality[key, k]), 3),
                    severity="high" if ratio[key] >= 1 else "moderate",
                    rule_version="threshold_events/1",
                    feedback=f"{metric.label}较参考{'大' if observed > reference else '小'}。",
                )
            )
    return sorted(result, key=lambda e: (e["start_ms"], e["metric"]))
