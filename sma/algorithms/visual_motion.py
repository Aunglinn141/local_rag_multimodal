"""Auxiliary fixed-camera motion comparison when joints cannot be aligned."""

import cv2
import numpy as np

from ..media import frames
from .recognition import ordered_path, sample_indices

VERSION = "visual-flow-1"
WIDTH, HEIGHT = 160, 120
BINS = 8
LIMITATION = "只比较画面运动方向、分布和节奏，无法据此判断关节角度、招式完成度或动作正误。"


def empty(reason):
    return dict(version=VERSION, score=None, reason=reason, limitation=LIMITATION)


def descriptor(before, after, dt):
    """Pool directional flow on changing pixels. Reject cuts and moving borders."""
    # Apply the same exposure transform to both frames so contrast recovery
    # cannot introduce inter-frame flicker.
    if np.median(before) > 155:
        lo, hi = np.percentile(before, (5, 95))
        if 3 <= hi - lo < 80:
            gain = min(3, 100 / (hi - lo))
            lut = np.clip(220 + gain * (np.arange(256) - hi), 0, 255).astype(np.uint8)
            before, after = cv2.LUT(before, lut), cv2.LUT(after, lut)
    delta = cv2.absdiff(before, after)
    mask = delta >= max(4, 3 * float(np.median(delta)))
    rim = np.ones_like(mask)
    rim[8:-8, 10:-10] = False
    if mask.mean() > 0.38 or mask[rim].mean() > 0.09 or np.median(delta) > 5:
        return None
    if mask.sum() < 24:
        return np.zeros(4 * BINS + 1, np.float32)
    flow = cv2.calcOpticalFlowFarneback(before, after, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag, angle = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1])
    # Include still border pixels. Conditioning on motion here would turn
    # one moving hand near an edge into evidence for a moving camera.
    if np.linalg.norm(np.median(flow[rim], axis=0)) > 0.35:
        return None
    y, x = np.nonzero(mask & (mag > 0.25) & (mag < 30))
    if len(y) < 20:
        return np.zeros(4 * BINS + 1, np.float32)
    # Pool in four soft spatial regions. Keep speed separate from direction.
    weight = np.minimum(12, mag[y, x])
    bins = np.rint(angle[y, x] * (BINS / (2 * np.pi))).astype(int) % BINS
    u, v = x / WIDTH, y / HEIGHT
    hist = np.concatenate(
        [
            np.bincount(bins, weight * w, minlength=BINS)
            for w in ((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v)
        ]
    )
    return np.r_[np.sqrt(hist / hist.sum()), weight.sum() / dt].astype(np.float32)


def extract(source, meta, span, tick):
    times = np.asarray(meta["pts_ms"], np.int64)
    wanted = sample_indices(times, *span)
    indices = np.unique(np.r_[0, wanted, len(times) - 1])
    targets = set(wanted)
    old, last = None, 0
    data, stamps = [], []
    with frames(source, meta, preferred_indices=indices) as stream:
        for i, frame in stream:
            if i > wanted[-1]:
                break
            if i not in targets:
                continue
            if len(stamps) % 12 == 0:
                tick()
            gray = cv2.cvtColor(
                cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
            )
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            if old is not None:
                dt = int(times[i] - last)
                row = descriptor(old, gray, dt) if 0 < dt <= 520 else None
                data.append(row if row is not None else np.full(4 * BINS + 1, np.nan, np.float32))
                stamps.append(int(times[i]))
            old, last = gray, times[i]
    return dict(times=np.array(stamps), motion=np.asarray(data, np.float32))


def subject_conflict(pose):
    return bool((pose.flags == 3).any() or np.mean(pose.flags == 2) > 0.05)


def compare(practice, reference, pose=None):
    """Return only an independently scoped motion index, never a posture grade."""
    t, clock = practice["times"], reference["times"]
    u, r = practice["motion"], reference["motion"]
    if min(len(t), len(clock)) < 6:
        return empty("可用于比较画面运动的片段太短")
    if pose is not None:
        if subject_conflict(pose):
            return empty("存在多人或跟踪跳变，无法可靠区分画面运动主体")
        # A single extra detection in a long video excludes the surrounding
        # frame pairs, not the whole recording. Never mutate cached features.
        conflict = pose.pts_ms[pose.flags == 2]
        if len(conflict):
            u = u.copy()
            drop = np.searchsorted(conflict, t + 250, side="right") > np.searchsorted(conflict, t - 550)
            u[drop] = np.nan
    for values in (u, r):
        if np.isfinite(values[:, -1]).mean() < 0.75:
            return empty("镜头移动、画面切换或采样间隔过大，请固定机位录制")
        moving = values[:, -1] > 0
        if moving.sum() < 5 or moving.mean() < 0.25:
            return empty("画面中的持续运动不足")
    active = (u[:, -1] > 0)[:, None] & (r[:, -1] > 0)
    # Histograms are stored as square roots. Hellinger distance penalizes
    # overlapping but differently distributed motions more than the dot alone.
    overlap = np.einsum("ik,jk->ij", np.nan_to_num(u[:, :-1]), np.nan_to_num(r[:, :-1])).clip(0, 1)
    similar = 1 - np.sqrt(1 - overlap)
    # Missing/idle frames cannot earn credit, even if both videos are still.
    cost = np.where(active, 1 - similar, 0.65)
    path = ordered_path(cost, t, clock)
    rows = np.arange(len(t))
    good = active[rows, path] & (similar[rows, path] >= 0.50)
    seen = np.unique(path[good])
    coverage = float(good.mean())
    if coverage < 0.40 or len(seen) < max(4, 0.30 * good.sum()) or t[good][-1] - t[good][0] < 800:
        return empty("两段视频没有足够持续且方向相近的画面运动")
    first, last = np.flatnonzero(good)[[0, -1]]
    ratio = (clock[seen[-1]] - clock[seen[0]]) / (t[last] - t[first])
    if not 0.35 <= ratio <= 2.8 or np.diff(clock[seen]).max() > max(2000, 0.25 * (t[last] - t[first])):
        return empty("画面运动无法形成连续对应的时间区间")
    # Include mismatched moving frames in the denominator. Compare the relative
    # energy curves so a uniform change of tempo is not penalised twice.
    moving = u[:, -1] > 0
    spatial = float(similar[rows[moving], path[moving]].mean())
    if spatial < 0.60:
        return empty("画面运动方向和分布差异较大，无法可靠比对")
    a, b = u[good, -1], r[path[good], -1]
    a, b = a / np.median(a), b / np.median(b)
    rhythm = float(np.mean(np.minimum(a, b) / np.maximum(a, b)))
    return dict(
        version=VERSION,
        score=round(100 * (0.75 * spatial + 0.25 * rhythm), 1),
        trajectory_score=round(100 * spatial, 1),
        rhythm_score=round(100 * rhythm, 1),
        coverage=round(coverage, 4),
        start_ms=int(t[first]),
        end_ms=int(t[last]),
        reference_start_ms=int(clock[seen[0]]),
        reference_end_ms=int(clock[seen[-1]]),
        limitation=LIMITATION,
    )
