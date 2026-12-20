import numpy as np

from .schema import BODY_JOINTS, Features, METRICS, Uncomparable


def uniform_samples(pts, fps, start, end):
    """Choose distinct nearest source frames, preserving their original timestamps."""
    inside = np.flatnonzero((pts >= start) & (pts <= end))
    if not len(inside):
        raise Uncomparable("动作片段中没有视频帧")
    if len(inside) == 1:
        return inside
    source = pts[inside]
    grid = np.arange(source[0], source[-1] + 0.1, 1000 / fps)
    right = np.searchsorted(source, grid).clip(1, len(source) - 1)
    nearest = np.where(grid - source[right - 1] <= source[right] - grid, right - 1, right)
    return inside[np.unique(np.r_[nearest, len(source) - 1])]


def normalize(xy):
    hips = (xy[:, 6] + xy[:, 7]) / 2
    shoulders = (xy[:, 0] + xy[:, 1]) / 2
    lengths = np.linalg.norm(shoulders - hips, axis=1)
    usable = lengths[np.isfinite(lengths) & (lengths > 2)]
    if not len(usable):
        raise Uncomparable("无法测量躯干尺度，请保持双肩和髋部可见")
    scale = float(np.median(usable))
    first = np.flatnonzero(np.isfinite(hips).all(axis=1))[0]
    return (xy - hips[:, None]) / scale, (hips - hips[first]) / scale, scale


def ema(xy, pts, cfg):
    out = xy.copy()
    for i, dt in enumerate(np.diff(pts), 1):
        if dt <= cfg.gap_ms:
            ok = np.isfinite(out[i - 1]) & np.isfinite(xy[i])
            alpha = -np.expm1(-dt / cfg.smooth_ms)
            out[i, ok] = out[i - 1, ok] + alpha * (xy[i, ok] - out[i - 1, ok])
    return out


def angle(a, b, c):
    u, v = a - b, c - b
    norm = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    cosine = np.divide(
        (u * v).sum(axis=1), norm, out=np.full(len(u), np.nan), where=norm > 1e-8
    )
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def one_euro(xy, pts, cfg):
    out = xy.copy()
    derivative = np.zeros_like(xy[0])
    for i, elapsed in enumerate(np.diff(pts), 1):
        if not 0 < elapsed <= cfg.gap_ms:
            derivative.fill(0)
            continue
        dt = elapsed / 1000
        ok = np.isfinite(xy[i]) & np.isfinite(xy[i - 1]) & np.isfinite(out[i - 1])
        alpha = 1 / (1 + 1 / (2 * np.pi * cfg.one_euro_derivative_hz * dt))
        derivative[~ok] = 0
        derivative[ok] += alpha * ((xy[i][ok] - xy[i - 1][ok]) / dt - derivative[ok])
        cutoff = cfg.one_euro_min_hz + cfg.one_euro_beta * abs(derivative[ok])
        gain = 1 / (1 + 1 / (2 * np.pi * cutoff * dt))
        out[i][ok] = out[i - 1][ok] + gain * (xy[i][ok] - out[i - 1][ok])
    return out


def savgol(xy, pts, cfg):
    # The extractor smooths on the uniform analysis grid. Keep each window
    # within one observed run of one coordinate.
    out = xy.copy().reshape(len(pts), -1)
    source = xy.reshape(len(pts), -1)
    half = max(1, round(cfg.savgol_window_ms * cfg.fps / 2000))
    width = 2 * half + 1
    if width <= cfg.savgol_degree:
        return xy.copy()
    x = np.arange(-half, half + 1, dtype=float)
    kernel = np.linalg.pinv(np.vander(x, cfg.savgol_degree + 1, increasing=True))[0]
    gaps = np.flatnonzero((np.diff(pts) > cfg.gap_ms) | (np.diff(pts) <= 0)) + 1
    for j, values in enumerate(source.T):
        valid = np.isfinite(values)
        edges = np.unique(
            np.r_[0, len(pts), gaps, np.flatnonzero(valid[1:] != valid[:-1]) + 1]
        )
        for a, b in zip(edges, edges[1:]):
            if valid[a] and b - a >= width:
                out[a + half : b - half, j] = np.convolve(
                    values[a:b], kernel, mode="valid"
                )
    return out.reshape(xy.shape)


def longest_run(mask, pts):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    if not len(edges):
        return 0.0
    dt = np.median(np.diff(pts)) if len(pts) > 1 else 0.0
    return max(pts[b - 1] - pts[a] + dt for a, b in edges.reshape(-1, 2))


def resample(pose, cfg, *, single_track=False):
    pts = pose.pts_ms
    if len(pts) < 3 or np.any(np.diff(pts) <= 0):
        raise Uncomparable("有效帧时间不足")
    grid = np.rint(np.arange(pts[0], pts[-1] + 0.01, 1000 / cfg.fps)).astype(np.int64)
    if len(grid) < 3:
        raise Uncomparable("动作时间过短")
    xy = np.full((len(grid), len(BODY_JOINTS), 2), np.nan)
    confidence = np.zeros(xy.shape[:2])
    interpolated = np.zeros(xy.shape[:2], bool)
    breaks = np.cumsum(np.isin(pose.flags, [2, 3]))
    for k in range(xy.shape[1]):
        valid = np.flatnonzero(
            pose.valid[:, k] & ((pose.flags == 0) if single_track else True)
        )
        if not len(valid):
            continue
        times = pts[valid]
        right = np.searchsorted(times, grid).clip(0, len(times) - 1)
        left = np.where(times[right] == grid, right, np.maximum(0, right - 1))
        ok = (
            (grid >= times[0])
            & (grid <= times[-1])
            & (times[right] - times[left] <= cfg.gap_ms)
        )
        if single_track:
            ok &= breaks[valid[left]] == breaks[valid[right]]
        for axis in range(2):
            xy[ok, k, axis] = np.interp(grid[ok], times, pose.xy[valid, k, axis])
        confidence[ok, k] = np.minimum(
            pose.confidence[valid[left[ok]], k], pose.confidence[valid[right[ok]], k]
        )
        interpolated[ok, k] = times[right[ok]] != grid[ok]
    return grid, xy, confidence, interpolated


def extract(pose, cfg, normalizer=normalize, smoother=ema):
    pts = pose.pts_ms
    coverage = float(pose.valid[:, :12].mean())
    track_ok = (
        longest_run(pose.flags != 0, pts) < cfg.sustained_ms
        and not (pose.flags == 3).any()
    )
    grid, xy, confidence, interpolated = resample(
        pose, cfg, single_track=cfg.motion_profile == "multichannel_v1"
    )
    q, hips, scale = normalizer(xy)
    q = smoother(q, grid, cfg)
    hips = smoother(hips, grid, cfg)
    torso = (q[:, 0] + q[:, 1]) / 2
    root = np.minimum(confidence[:, 6], confidence[:, 7])
    columns, qualities = [], []

    def add(values, joints):
        columns.append(values)
        qualities.append(np.minimum(root, confidence[:, joints].min(axis=1)))

    for a, b, c in ((6, 0, 2), (0, 2, 4), (0, 6, 8), (6, 8, 10)):
        for off in (0, 1):
            inds = [a + off, b + off, c + off]
            add(angle(*(q[:, k] for k in inds)), inds)
    for base in (4, 12, 4, 10):
        for k in (base, base + 1):
            for axis in range(2):
                add(q[:, k, axis], [k])
    add(np.linalg.norm(q[:, 10] - q[:, 11], axis=1), [10, 11])
    add(np.degrees(np.arctan2(torso[:, 0], -torso[:, 1])), [0, 1])
    for axis in range(2):
        add(hips[:, axis], [6, 7])

    # Compute rhythm before alignment. Normalize rate within each clip so uniform
    # tempo changes do not count as pauses or accelerations.
    limbs = q[:, [4, 5, 10, 11]] + hips[:, None]
    deltas = np.linalg.norm(np.diff(limbs, axis=0), axis=2)
    counts = np.isfinite(deltas).sum(axis=1)
    speed = np.divide(
        np.nansum(deltas, axis=1), counts, out=np.full(len(counts), np.nan), where=counts >= 3
    )
    speed *= 1000 / np.diff(grid)
    speed = np.r_[speed[0], speed]
    usable = speed[np.isfinite(speed)]
    baseline = max(float(np.quantile(usable, 0.75)), 0.10) if len(usable) else 1.0
    relative = speed / baseline
    for values in (
        relative,
        np.where(np.isfinite(speed), (relative < 0.14).astype(float), np.nan),
        np.abs(np.diff(relative, prepend=relative[0])),
    ):
        add(values, [4, 5, 10, 11])
    matrix = np.column_stack(columns)
    conf = np.column_stack(qualities)
    matrix[conf < cfg.confidence_min] = np.nan
    assert matrix.shape[1] == len(METRICS)
    shoulder_width = q[:, 0, 0] - q[:, 1, 0]
    finite = shoulder_width[np.isfinite(shoulder_width)]
    facing = float(np.median(finite)) if len(finite) else 0.0
    right = np.searchsorted(pts, grid).clip(1, len(pts) - 1)
    nearest = np.where(grid - pts[right - 1] <= pts[right] - grid, right - 1, right)
    return Features(
        matrix,
        conf,
        grid,
        pose.frame_index[nearest],
        interpolated,
        scale,
        facing,
        coverage,
        track_ok,
    )
