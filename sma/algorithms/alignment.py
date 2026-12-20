from dataclasses import replace

import numpy as np

from .features import longest_run
from .schema import METRICS, MotionMismatch, Uncomparable


def align(
    user,
    ref,
    cfg,
    phase_ms=(),
    tick=lambda: None,
    *,
    channel_cost=None,
    active_metrics=None,
):
    active = (
        active_metrics
        if active_metrics is not None
        else [i for i, m in enumerate(METRICS) if m.group != "smoothness"]
    )
    profile = [cfg.alignment_scales[METRICS[i].name] for i in active]
    scale = np.array([p.value for p in profile])
    weight = np.array([p.weight for p in profile])
    x, y = user.values[:, active] / scale, ref.values[:, active] / scale
    n, m = len(x), len(y)
    if min(n, m) < 2 or max(n, m) > (cfg.max_run + 1) * min(n, m):
        raise Uncomparable("动作采样长度无法满足连续步数约束")
    coverage = np.minimum(np.isfinite(x).mean(axis=0), np.isfinite(y).mean(axis=0))
    reliable = coverage >= np.array([p.coverage for p in profile])
    if weight[reliable].sum() < cfg.common_min * weight.sum():
        raise Uncomparable("共同有效的姿态指标不足")
    x, y, weight = x[:, reliable], y[:, reliable], weight[reliable]

    def spans(sequence):
        return np.nanpercentile(sequence, 95, axis=0) - np.nanpercentile(
            sequence, 5, axis=0
        )

    expected = spans(y)
    if channel_cost is not None and not np.any(expected > .30):
        raise Uncomparable("参考片段缺少可辨认的动作变化，无法评估完整动作")
    moving = expected > 1.0
    if (
        moving.any()
        and np.average(spans(x)[moving] / expected[moving], weights=weight[moving])
        < 0.35
    ):
        raise MotionMismatch("练习片段缺少参考动作的主要运动幅度")

    # Search for ordered stage witnesses before warping. A short deleted
    # peak should not disappear in the mean cost of a long path.
    previous = -1
    anchors = []
    checkpoints = {}
    for t in phase_ms:
        k = int(np.abs(ref.pts_ms - t).argmin())
        center = k / (m - 1)
        candidates = np.flatnonzero(
            (np.abs(np.arange(n) / (n - 1) - center) <= cfg.progress_window)
            & (np.arange(n) > previous)
        )
        diffs = x[candidates] - y[k]
        common = np.isfinite(diffs)
        mass = common @ weight
        distances = np.sqrt(
            np.sum(np.where(common, diffs, 0.0) ** 2 * weight, axis=1)
            / np.maximum(mass, 1e-12)
        )
        acceptable = candidates[
            (mass >= cfg.common_min * weight.sum()) & (distances <= cfg.phase_limit)
        ]
        if not len(acceptable):
            raise Uncomparable("用户视频缺少按顺序出现的参考阶段")
        if channel_cost is not None:
            # The path itself must visit a valid witness. Keep all viable
            # matches for DP; the preferred one only seeds coarse sampling.
            order = np.lexsort(
                (
                    abs(acceptable / (n - 1) - center),
                    distances[np.isin(candidates, acceptable)],
                )
            )
            allowed = np.zeros(n, dtype=bool)
            allowed[acceptable] = True
            if k in checkpoints:
                raise Uncomparable("两个阶段标记落在同一参考采样帧")
            checkpoints[k] = allowed
            previous = acceptable[0]
            if 0 < k < m - 1:
                anchors.append((int(acceptable[order[0]]), k))
        else:
            previous = acceptable[0]
    # Every state has its own predecessor. Keeping only the cheapest path per
    # cell can discard the only path that satisfies the consecutive-step bound.
    run = cfg.max_run
    width = min(m, int(2 * cfg.progress_window * (m - 1)) + 4)
    centerline = None
    if cfg.motion_profile == "multichannel_v1" and n * width > 1_500_000:
        # Solve a coarse path, then evaluate every original sample in a narrow
        # corridor. Keep mandatory checkpoints on both resolutions.
        stride = max(2, int(np.ceil(np.sqrt(n * width / 350_000))))
        us = np.unique(
            np.r_[np.arange(0, n, stride), n - 1, [a for a, _ in anchors]]
        ).astype(int)
        rs = np.unique(
            np.r_[
                np.arange(0, m, stride),
                m - 1,
                [np.abs(ref.pts_ms - t).argmin() for t in phase_ms],
            ]
        ).astype(int)

        def subset(seq, indices):
            return replace(
                seq,
                values=seq.values[indices],
                pts_ms=seq.pts_ms[indices],
                frame_index=seq.frame_index[indices],
                confidence=seq.confidence[indices],
                interpolated=seq.interpolated[indices],
            )

        reduced_cost = (
            (lambda i, j: channel_cost(us[i], rs[j]))
            if channel_cost is not None
            else None
        )
        coarse, _ = align(
            subset(user, us),
            subset(ref, rs),
            cfg,
            phase_ms,
            tick,
            channel_cost=reduced_cost,
            active_metrics=active,
        )
        ci, cj = coarse.T
        guide = np.bincount(ci, weights=rs[cj]) / np.bincount(ci)
        centerline = np.interp(np.arange(n), us, guide).round().astype(int)
        radius = max(12, 4 * stride * run)
        width = min(width, 2 * radius + 1)
    parents = np.full((n, width, 1 + 2 * run), 255, np.uint8)
    offsets = np.zeros(n, int)
    local = np.full((n, width), np.inf)
    prev = np.full((m, 1 + 2 * run), np.inf)
    for i in range(n):
        if i % 16 == 0:
            tick()
        progress = i / (n - 1)
        lo = max(0, int(np.ceil((progress - cfg.progress_window) * (m - 1) - 1e-8)))
        hi = min(
            m, int(np.floor((progress + cfg.progress_window) * (m - 1) + 1e-8)) + 1
        )
        if centerline is not None:
            lo = max(lo, centerline[i] - radius)
            hi = min(hi, centerline[i] + radius + 1)
        if hi <= lo:
            raise Uncomparable("受限进度带内缺少可达的参考帧")
        offsets[i] = lo
        j = np.arange(lo, hi)
        delta = y[j] - x[i]
        mask = np.isfinite(delta)
        mass = mask @ weight
        cost = np.sqrt(
            np.sum(np.where(mask, delta, 0.0) ** 2 * weight, axis=1)
            / np.maximum(mass, 1e-12)
        )
        cost[mass < weight.sum() * cfg.common_min] = np.inf
        if channel_cost is not None:
            supported = np.isfinite(cost)
            cost = channel_cost(i, j)
            cost[~supported] = np.inf
            for ref_anchor, allowed in checkpoints.items():
                if lo <= ref_anchor < hi and not allowed[i]:
                    cost[ref_anchor - lo] = np.inf
        local[i, : len(j)] = cost
        cur = np.full_like(prev, np.inf)
        back = parents[i, : len(j)]
        if i:
            diag = prev[np.maximum(j - 1, 0)]
            back[:, 0] = np.argmin(diag, axis=1)
            cur[j, 0] = np.where(j > 0, diag.min(axis=1) + cost, np.inf)
            # vertical runs start only from diagonal or horizontal states
            candidates = prev[j, : run + 1]
            back[:, run + 1] = np.argmin(candidates, axis=1)
            cur[j, run + 1] = candidates.min(axis=1) + cost
            for k in range(run + 2, 2 * run + 1):
                cur[j, k] = prev[j, k - 1] + cost
                back[:, k] = k - 1
        else:
            cur[0, 0] = cost[0]
        first = j[1:]
        if len(first):
            states = np.r_[0, np.arange(run + 1, 2 * run + 1)]
            candidates = cur[first - 1][:, states]
            cur[first, 1] = candidates.min(axis=1) + cost[1:]
            back[1:, 1] = states[np.argmin(candidates, axis=1)]
            for k in range(2, run + 1):
                cur[first, k] = cur[first - 1, k - 1] + cost[1:]
                back[1:, k] = k - 1
        prev = cur

    state = int(prev[-1].argmin())
    if not np.isfinite(prev[-1, state]):
        raise Uncomparable("有效关节或动作顺序不足，未找到覆盖首尾的对齐路径")
    i, j = n - 1, m - 1
    path = []
    while True:
        path.append((i, j))
        if i == j == 0:
            break
        next_state = parents[i, j - offsets[i], state]
        i -= int(state == 0 or state > run)
        j -= int(state <= run)
        state = int(next_state)
    path = np.array(path[::-1], dtype=np.int32)
    ui, ri = path.T
    errors = local[ui, ri - offsets[ui]]
    if channel_cost is not None:
        # Background or rhythm agreement cannot conceal a sustained wrong pose.
        delta = x[ui] - y[ri]
        shared = np.isfinite(delta)
        mass = shared @ weight
        posture = np.sqrt(
            np.sum(np.where(shared, delta, 0) ** 2 * weight, axis=1) / mass
        )
        frame_posture = np.bincount(ui, weights=posture) / np.bincount(ui)
        if (
            longest_run(frame_posture > cfg.phase_limit, user.pts_ms)
            >= cfg.sustained_ms
        ):
            raise MotionMismatch("对齐后仍有持续姿态错配，无法确认动作完整")
    frame_error = np.bincount(ui, weights=errors) / np.bincount(ui)
    if longest_run(frame_error > cfg.phase_limit, user.pts_ms) >= cfg.sustained_ms:
        raise MotionMismatch("持续姿态错配，可能遗漏动作或机位不一致")
    # Each annotated reference checkpoint must have a sufficiently close
    # witness on the ordered path, including the beginning and end.
    for t in (ref.pts_ms[0], *phase_ms, ref.pts_ms[-1]):
        nearby = np.abs(ref.pts_ms[ri] - t) <= max(90, 1000 / cfg.fps)
        if not nearby.any() or np.median(errors[nearby]) > cfg.phase_limit:
            raise Uncomparable("起止姿态或标记阶段缺少匹配证据")
    return path, float(errors.mean())
