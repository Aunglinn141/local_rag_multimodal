"""Select one continuous interval on the original pose timeline."""

import numpy as np

from .schema import Uncomparable


def _posture_change(pose, indices):
    """Maximum observed joint displacement in units of the initial torso length."""
    first = indices[0]
    anchor = pose.xy[first]
    torso = np.linalg.norm(anchor[[0, 1]].mean(axis=0) - anchor[[6, 7]].mean(axis=0))
    visible = pose.valid[indices, :12] & pose.valid[first, :12]
    distance = np.linalg.norm(pose.xy[indices, :12] - anchor[:12], axis=2)
    reliable = (visible.sum(axis=1) >= 8) & (torso >= 2)
    return np.where(visible, distance, 0).max(axis=1) / max(2, torso), reliable


def _after_idle(pose, indices):
    """Walk inward from one end of a reliably observed run, in either direction."""
    first = indices[0]
    elapsed = np.abs(pose.pts_ms[indices] - pose.pts_ms[first])
    if elapsed[-1] < 2300:
        return first
    # Compare to the opening posture so gradual movement can accumulate.
    excursion, reliable = _posture_change(pose, indices)
    changed = (excursion > 0.12) & reliable
    edges = np.flatnonzero(np.diff(np.r_[False, changed, False])).reshape(-1, 2)
    for start, stop in edges:
        if elapsed[stop - 1] - elapsed[start] >= 300:
            # A slow start may take time to cross the confirmation threshold.
            onset = np.flatnonzero(excursion[:start + 1] > 0.03)[0]
            if elapsed[onset] < 2000 or not reliable[:start].all():
                break
            # Keep the preparation or final hold next to the movement.
            return indices[np.searchsorted(elapsed, elapsed[onset] - 650)]
    return first


def _outer_runs(pose, runs):
    # An isolated, still presenter can precede a cut to a different person.
    # Remove such a shot only when another shot contains sustained movement.
    if len(runs) == 1:
        return runs[0], runs[0]
    stationary = []
    has_motion = False
    for run in runs:
        excursion, reliable = _posture_change(pose, run)
        pts = pose.pts_ms[run]
        stationary.append(pts[-1] - pts[0] >= 2000 and reliable.all() and excursion.max() <= 0.06)
        moving = (excursion > 0.12) & reliable
        spans = np.flatnonzero(np.diff(np.r_[False, moving, False])).reshape(-1, 2)
        has_motion |= any(pts[b - 1] - pts[a] >= 300 for a, b in spans)
    if has_motion:
        keep = np.flatnonzero(~np.asarray(stationary))
        return runs[keep[0]], runs[keep[-1]]
    return runs[0], runs[-1]


def action_slice(pose):
    pts = pose.pts_ms
    body = (
        (pose.flags == 0)
        & pose.valid[:, [0, 1, 6, 7]].all(axis=1)
        & pose.valid[:, 10:12].any(axis=1)
        & (pose.valid[:, :12].sum(axis=1) >= 8)
    )
    observed = np.flatnonzero(body)
    if observed.size:
        cadence = np.median(np.diff(pts)) if len(pts) > 1 else 0
        gap = np.diff(pts[observed]) > max(250, 1.5 * cadence)
        changed_person = np.diff(np.cumsum(pose.flags == 3)[observed]) > 0
        splits = np.flatnonzero(gap | changed_person) + 1
        runs = [
            r for r in np.split(observed, splits)
            if len(r) >= 3 and pts[r[-1]] - pts[r[0]] >= 350
        ]
        if runs:
            leading, trailing = _outer_runs(pose, runs)
            start = _after_idle(pose, leading)
            end = _after_idle(pose, trailing[::-1])
            if start >= end:
                start, end = runs[0][0], runs[-1][-1]
            return slice(int(start), int(end) + 1)
        if body.all():
            return slice(0, len(pts))
    raise Uncomparable("未找到持续可见的单人全身片段，请核对动作起止时间或全身是否入镜")
