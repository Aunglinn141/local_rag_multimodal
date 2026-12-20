"""Single-image measurements using the configured scoring pose estimator."""

import numpy as np

from ..algorithms.features import angle
from ..algorithms.taichi import TRACK
from ..images import read_still


def still_pose(jobs, cfg, source):
    frame = np.asarray(read_still(source))[:, :, ::-1].copy()
    with jobs.policy.inference:
        model = jobs.pipeline.load_model(cfg)
        points, confidence = model.detect(frame)
    tracker = jobs.registry.get(cfg, "tracker")()
    return tracker.select(points, confidence, frame.shape, cfg.confidence_min)


def measure_posture(jobs, source):
    """Measure visible joints in the camera plane. Motion scores require a video."""
    _, cfg = jobs.snapshot()
    xy, _, valid, flag = still_pose(jobs, cfg, source)
    result = dict(
        provider=cfg.pose, status="static", score=None, angles_deg={}, reason=None
    )
    if flag:
        result["reason"] = TRACK.get(int(flag), "未获得稳定的单人骨架")
        return result
    for label, joints in (("肘", (0, 2, 4)), ("膝", (6, 8, 10))):
        for offset, side in enumerate(("左", "右")):
            a, b, c = (joint + offset for joint in joints)
            if valid[[a, b, c]].all():
                measured = angle(xy[[a]], xy[[b]], xy[[c]])[0]
                if np.isfinite(measured):
                    result["angles_deg"][side + label] = round(float(measured), 1)
    if not result["angles_deg"]:
        result["reason"] = "当前画面没有足够清晰的肘部或膝部关键点"
    return result
