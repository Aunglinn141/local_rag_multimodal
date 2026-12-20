"""Deterministic numeric regression used when publishing a profile."""

import numpy as np

from .algorithms.schema import Pose
from .algorithms.scoring import matched


def fixture(frames=45, duration_ms=3000):
    pts = np.rint(np.linspace(0, duration_ms, frames)).astype(np.int64)
    t = np.linspace(0, 1, frames)
    body = np.array(
        [
            [65, 70],
            [105, 70],
            [54, 92],
            [115, 92],
            [49, 115],
            [120, 115],
            [72, 130],
            [98, 130],
            [62, 165],
            [105, 164],
            [56, 202],
            [116, 201],
            [49, 204],
            [124, 203],
        ],
        np.float32,
    )
    xy = np.repeat(body[None], frames, axis=0)
    for k, amount in ((2, 10), (3, -8), (4, 35), (5, -22), (8, 8), (10, 12), (12, 12)):
        xy[:, k, 0] += amount * np.sin(2 * np.pi * t)
        xy[:, k, 1] -= abs(amount) * np.sin(np.pi * t)
    xy[:, :, 0] += (16 * t)[:, None]
    confidence = np.full(xy.shape[:2], 0.97, np.float32)
    return Pose(xy, confidence, confidence > 0, pts, np.zeros(frames, np.uint8), np.arange(frames))


def golden(cfg, registry):
    p = fixture()
    feat = registry.get(cfg, "features")(
        p, cfg, registry.get(cfg, "normalization"), registry.get(cfg, "smoothing")
    )
    path, distance = registry.get(cfg, "alignment")(feat, feat, cfg, ())
    errors, _, _ = matched(feat, feat, path)
    scores, score = registry.get(cfg, "scoring")(errors, cfg)
    if score != 100 or distance > 1e-7 or any(v != 100 for v in scores.values()):
        raise ValueError("黄金样本自比回归失败")
