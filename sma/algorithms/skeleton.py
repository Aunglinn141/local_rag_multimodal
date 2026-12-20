"""Full-video, multi-person observations for visual playback."""

import cv2
import numpy as np

from ..media import frames
from .features import uniform_samples
from .pose import RTMW
from .schema import HEAD_EDGES, LEGACY_JOINTS, LIMB_EDGES


def observe_people(source, meta, model, fps, tick):
    pts = np.asarray(meta["pts_ms"], dtype=np.int64)
    indices = uniform_samples(pts, fps, pts[0], pts[-1])
    wanted = set(indices)
    cuts, starts, points, scores = [], [0], [], []
    with frames(source, meta, preferred_indices=indices) as stream:

        def samples():
            previous = None
            for index, frame in stream:
                if index in wanted:
                    thumb = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
                    cuts.append(
                        previous is None or cv2.absdiff(previous, thumb).mean() > 50
                    )
                    previous = thumb
                    yield index, frame

        inputs = samples()
        if isinstance(model, RTMW) and model.identity["device"] == "cuda":
            results = model.detect_sequence(inputs)
        else:
            detect = getattr(model, "detect_people", model.detect)
            results = ((i, frame.shape, detect(frame)) for i, frame in inputs)
        try:
            for _, _, (xy, conf) in results:
                tick()
                points.append(xy)
                scores.append(conf)
                starts.append(starts[-1] + len(conf))
        finally:
            results.close()
    return dict(
        pts=pts[indices],
        cuts=np.asarray(cuts),
        starts=np.asarray(starts),
        xy=np.concatenate(points).astype(np.float32),
        scores=np.concatenate(scores).astype(np.float32),
    )


def has_bones(mask):
    return any(np.any(mask[..., a] & mask[..., b]) for a, b in (*LIMB_EDGES, *HEAD_EDGES)
               if max(a, b) < mask.shape[-1])


def possible_points(trace, width, height, threshold):
    xy = trace["xy"]
    inside = (
        np.isfinite(xy).all(axis=2)
        & (xy >= 0).all(axis=2)
        & (xy < (width, height)).all(axis=2)
    )
    return inside & (trace["scores"] >= threshold * 0.5)


def _distinct_people(people, xy, observed, scores):
    """A detector may return a full-body box and a second crop of the same person."""
    if len(people) < 2:
        return people
    ranked = sorted(
        people, key=lambda p: (observed[p].sum(), scores[p].sum()), reverse=True
    )
    kept = []
    for p in ranked:
        for k in kept:
            common = observed[p] & observed[k]
            if common.sum() < 4 or not common[[0, 1, 6, 7]].any():
                continue
            extent = np.ptp(xy[p, common], axis=0).max()
            distance = np.linalg.norm(xy[p, common] - xy[k, common], axis=1)
            if np.mean(distance <= max(4, 0.05 * extent)) >= 0.75:
                break
        else:
            kept.append(p)
    return kept


def _link_people(trace, observed, max_gap_ms):
    """Mutual nearest poses, measured in body lengths. Break ambiguous tracks."""
    pts, xy = trace["pts"], trace["xy"][:, :len(LEGACY_JOINTS)]
    observed = observed[:, :len(LEGACY_JOINTS)]
    tracks, active = [], []
    for i, t in enumerate(pts):
        active = [
            k
            for k in active
            if not trace["cuts"][i] and t - pts[tracks[k][-1][0]] <= max_gap_ms
        ]
        people = _distinct_people(
            range(trace["starts"][i], trace["starts"][i + 1]),
            xy,
            observed,
            trace["scores"][:, :len(LEGACY_JOINTS)],
        )
        costs = np.full((len(active), len(people)), np.inf)
        for row, k in enumerate(active):
            _, previous = tracks[k][-1]
            for col, person in enumerate(people):
                common = observed[person] & observed[previous]
                if common.sum() < 2:
                    continue
                size = max(12.0, np.ptp(xy[previous, observed[previous]], axis=0).max())
                delta = np.linalg.norm(
                    xy[person, common] - xy[previous, common], axis=1
                )
                cost = np.median(delta) / size
                if cost < 0.4:
                    costs[row, col] = cost
        # If multiple assignments have nearly the same cost, start a new
        # identity rather than interpolating between two overlapping people.
        carry = [k for row, k in enumerate(active) if not np.isfinite(costs[row]).any()]
        for col, person in enumerate(people):
            ranked = np.argsort(costs[:, col])
            linked = False
            if len(ranked) and np.isfinite(costs[ranked[0], col]):
                row = ranked[0]
                cost = costs[row, col]
                linked = (
                    np.count_nonzero(costs[:, col] <= cost + 0.08) == 1
                    and np.count_nonzero(costs[row] <= cost + 0.08) == 1
                )
            if linked:
                k = active[row]
            else:
                k = len(tracks)
                tracks.append([])
            tracks[k].append((i, person))
            carry.append(k)
        active = carry
    return tracks


def visual_poses(trace, width, height, threshold, max_gap_ms):
    """Per sample list of (display-pixel coordinates, directly observed mask).

    Each missing interval needs witnesses of the same joint and identity on
    both sides. Low-confidence model estimates can also describe a partially
    visible person in a single frame.
    """
    pts, xy = trace["pts"], trace["xy"]
    plausible = possible_points(trace, width, height, threshold)
    observed = plausible & (trace["scores"] >= threshold)
    frames_out = [[] for _ in pts]
    for track in _link_people(trace, observed, max_gap_ms):
        first, last = track[0][0], track[-1][0]
        rows, people = np.asarray(track).T
        local = rows - first
        coords = np.full((last - first + 1, xy.shape[1], 2), np.nan, np.float32)
        measured = np.zeros(coords.shape[:2], dtype=bool)
        coords[local] = np.where(plausible[people, :, None], xy[people], np.nan)
        measured[local] = observed[people]
        times = pts[first : last + 1]
        for joint in range(xy.shape[1]):
            anchors = np.flatnonzero(measured[:, joint])
            for gap in np.flatnonzero(np.diff(anchors) > 1):
                start, end = anchors[gap : gap + 2]
                elapsed = times[end] - times[start]
                if elapsed <= max_gap_ms:
                    weight = (times[start + 1 : end] - times[start]) / elapsed
                    coords[start + 1 : end, joint] = coords[start, joint] + weight[
                        :, None
                    ] * (coords[end, joint] - coords[start, joint])
        for i, (points, mask) in enumerate(zip(coords, measured), first):
            if np.isfinite(points).any():
                frames_out[i].append((points, mask))
    return frames_out
