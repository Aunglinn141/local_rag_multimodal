"""Locate a continuous practice in ordered, labelled demonstration sequences."""

from dataclasses import dataclass

import numpy as np

from . import taichi
from .features import uniform_samples
from .limbs import directions

VERSION = "ordered-limbs-1"
MAX_SAMPLES = 1440


@dataclass
class Track:
    times: np.ndarray
    limbs: np.ndarray
    tips: np.ndarray
    facing: np.ndarray


def sample_indices(times, start, end):
    fps = min(5.0, (MAX_SAMPLES - 1) * 1000 / max(end - start, 1))
    return uniform_samples(times, fps, start, end)


def describe(pose, span):
    i = sample_indices(pose.pts_ms, *span)
    xy = pose.xy[i, :12].astype(np.float32)
    valid = pose.valid[i, :12] & (pose.flags[i, None] == 0)
    hips = xy[:, 6:8].mean(axis=1)
    torso = np.linalg.norm(xy[:, :2].mean(axis=1) - hips, axis=1)
    tips = (xy[:, [4, 5, 10, 11]] - hips[:, None]) / np.maximum(2, torso[:, None, None])
    tips[~valid[:, [4, 5, 10, 11]]] = np.nan
    return Track(pose.pts_ms[i], directions(xy, valid), tips, taichi.orientation(pose)[i])


def distances(user, ref):
    """Masked arm/leg direction distance plus relative hand and foot positions."""
    shape = len(user.times), len(ref.times)
    squared = np.zeros(shape, np.float32)
    counts = np.zeros(shape, np.uint8)
    for j in range(8):
        a, b = user.limbs[:, j], ref.limbs[:, j]
        common = a.any(axis=1)[:, None] & b.any(axis=1)
        dots = np.einsum("ik,jk->ij", a, b)
        squared += np.where(common, np.maximum(0, 2 - 2 * dots), 0)
        counts += common
        if j == 3:
            arms = counts.copy()
    visible = (arms >= 2) & (counts - arms >= 2) & (counts >= 6)
    visible &= taichi.compatible_facing(user.facing[:, None], ref.facing)
    for j in range(4):
        a, b = user.tips[:, j], ref.tips[:, j]
        diff = (a[:, None, 0] - b[:, 0]) ** 2 + (a[:, None, 1] - b[:, 1]) ** 2
        common = np.isfinite(diff)
        squared += np.where(common, np.minimum(diff, 4), 0)
        counts += common
    return np.where(visible, np.sqrt(squared / counts.clip(min=1)), np.inf)


def ordered_path(cost, times, clock):
    """Free entry/exit, monotone time, limited speed changes and penalised omissions."""
    n, m = cost.shape
    if not n or not m:
        raise ValueError("时间序列不能为空")
    if m == 1:
        return np.zeros(n, np.int32)
    back = np.empty((n, m), np.int32)
    grid = np.arange(m)
    prev = cost[0].copy()
    step = max(1, np.median(np.diff(clock)))
    for i in range(1, n):
        nominal = (times[i] - times[i - 1]) / step
        # A cut may jump over a form. Never count the skipped frames as evidence.
        best = np.minimum.accumulate(prev)
        back[i] = np.maximum.accumulate(np.where(prev == best, grid, 0))
        best += 0.95
        for d in range(min(m, 1 + max(3, int(np.ceil(nominal * 3))))):
            candidate = prev[: m - d] + 0.03 * abs(d - nominal)
            take = candidate < best[d:]
            np.copyto(best[d:], candidate, where=take)
            np.copyto(back[i, d:], grid[: m - d], where=take, casting="unsafe")
        prev = best + cost[i]
    path = np.empty(n, np.int32)
    path[-1] = prev.argmin()
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def moves(track, rows):
    """Translation and scale changes alone do not constitute a form."""
    tips = track.tips[rows]
    for tip in tips.transpose(1, 0, 2):
        visible = tip[np.isfinite(tip).all(axis=1)]
        if len(visible) >= 3 and np.linalg.norm(np.ptp(visible, axis=0)) >= 0.14:
            return True
    return False


def boundaries(meta, span):
    """Use the reference's own labelled order. Never invent forms from elapsed time."""
    left, right = span
    marks = np.asarray(meta.get("phase_ms", []), dtype=int)
    edges = np.r_[left, marks[(marks > left) & (marks < right)], right]
    if meta.get("phase_names"):
        return edges, taichi.phase_names(meta, edges)
    title = meta["action_id"]
    if not len(marks) and any(name in title for name in taichi.FORMS):
        return edges, [title]
    return edges, [None] * (len(edges) - 1)


def classify(user, ref, meta, span):
    """The confidence is a bounded evidence index, not a calibrated probability."""
    t, clock = user.times, ref.times
    if min(len(t), len(clock)) < 3:
        return None
    cost = distances(user, ref)
    path = ordered_path(np.minimum(cost, 0.75), t, clock)
    aligned = cost[np.arange(len(t)), path]
    good = (aligned < 0.55) & (aligned <= cost.min(axis=1) + 0.20)
    if not good.any() or not moves(user, good):
        return None
    edges, names = boundaries(meta, span)
    phase = np.searchsorted(edges[1:-1], clock[path], side="right")
    # Break at tracking gaps, including subtitle cards. A missed observation
    # cannot stretch a supported interval over a different person.
    indices = np.flatnonzero(good)
    gaps = np.diff(t[indices]) > max(450, np.median(np.diff(t)) * 1.6)
    splits = np.flatnonzero(gaps | (np.diff(phase[indices]) != 0)) + 1
    segments = []
    supported = np.zeros(len(t), bool)
    for rows in np.split(indices, splits):
        if len(rows) < 3 or t[rows[-1]] - t[rows[0]] < 380 or len(np.unique(path[rows])) < 2:
            continue
        if not moves(user, rows) or not moves(ref, path[rows]):
            continue
        j = int(phase[rows[0]])
        density = len(rows) / (rows[-1] - rows[0] + 1)
        strength = float(np.mean(1 - aligned[rows] / 0.75)) * density
        if strength < 0.48:
            continue
        supported[rows] = True
        segments.append(
            dict(
                name=names[j],
                phase=j + 1,
                confidence=round(float(min(strength, 1)), 3),
                start_ms=int(t[rows[0]]),
                end_ms=int(t[rows[-1]]),
                reference_start_ms=int(clock[path[rows[0]]]),
                reference_end_ms=int(clock[path[rows[-1]]]),
            )
        )
    coverage = float(supported.mean())
    if not segments or coverage < 0.33:
        return None
    # A repeated title alone does not identify its occurrence. Require an
    # observed adjacent *different* form that distinguishes the two positions.
    observed = [s["phase"] - 1 for s in segments]
    for k, seg in enumerate(segments):
        name, j = seg["name"], observed[k]
        if not name or names.count(name) < 2:
            continue
        candidates = [i for i, label in enumerate(names) if label == name]
        for delta in (-1, 1):
            if not 0 <= k + delta < len(segments) or observed[k + delta] != j + delta:
                continue
            before, after = sorted((seg, segments[k + delta]), key=lambda part: part["start_ms"])
            if after["start_ms"] - before["end_ms"] > 1000:
                continue
            neighbor = names[j + delta]
            if not neighbor or neighbor == name:
                continue
            candidates = [
                i for i in candidates if 0 <= i + delta < len(names) and names[i + delta] == neighbor
            ]
        if len(candidates) > 1:
            seg.update(
                phase=None,
                candidate_phases=[i + 1 for i in candidates],
                reference_start_ms=None,
                reference_end_ms=None,
            )
    confidence = float((1 - aligned[supported] / 0.75).mean()) * np.sqrt(coverage)
    return dict(
        method="skeleton_sequence",
        version=VERSION,
        confidence=round(float(confidence), 4),
        coverage=round(coverage, 4),
        segments=segments,
        labelled=any(names),
    )
