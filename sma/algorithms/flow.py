"""Sparse RGB motion in the person's ROI, compensated using background tracks."""

import cv2
import numpy as np

from ..media import frames

CELLS = 4
BINS = 8
# Per cell: median and upper-quartile speed, RMS speed, energy change, angle histogram.
WIDTH = 4 + BINS
MAX_EDGE = 384


def body_box(points, valid, factor, shape):
    if valid[:12].sum() < 8 or not valid[[0, 1, 6, 7]].all():
        return None
    points = points[valid] * factor
    low, high = points.min(axis=0), points.max(axis=0)
    pad = np.maximum((high - low) * 0.15, 3)
    low = np.maximum(0, np.floor(low - pad)).astype(int)
    high = np.minimum(shape[::-1], np.ceil(high + pad)).astype(int)
    return np.r_[low, high] if (high - low >= 12).all() else None


def tracks(old, new, mask, count):
    pts = cv2.goodFeaturesToTrack(old, count, 0.012, 3, mask=mask, blockSize=3)
    if pts is None:
        return np.empty((0, 2)), np.empty((0, 2))
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, 0.03)
    opts = {"winSize": (15, 15), "maxLevel": 2, "criteria": criteria}
    dest, status, _ = cv2.calcOpticalFlowPyrLK(old, new, pts, None, **opts)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(new, old, dest, None, **opts)
    good = (status.ravel() > 0) & (reverse.ravel() > 0)
    good &= np.linalg.norm(back[:, 0] - pts[:, 0], axis=1) <= 1
    good &= ((dest[:, 0] >= 0) & (dest[:, 0] < new.shape[::-1])).all(axis=1)
    return pts[good, 0], dest[good, 0]


def describe(old, new, box, next_box, pixels_per_unit, dt):
    result = np.full((CELLS, WIDTH), np.nan, np.float32)
    background = np.full(old.shape, 255, np.uint8)
    for x0, y0, x1, y1 in (box, next_box):
        background[y0:y1, x0:x1] = 0
    a, b = tracks(old, new, background, 140)
    if len(a):
        dest = b.astype(int)
        outside = background[dest[:, 1], dest[:, 0]] > 0
        a, b = a[outside], b[outside]
    if len(a) < 8:
        return result, np.nan
    transform, inliers = cv2.estimateAffinePartial2D(
        a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if transform is None or inliers.sum() < max(8, 0.7 * len(a)):
        return result, np.nan
    support = a[inliers.ravel().astype(bool)]
    if cv2.contourArea(cv2.convexHull(support)) < old.size * 0.06:
        return result, np.nan
    residual = np.linalg.norm(b - (a @ transform[:, :2].T + transform[:, 2]), axis=1)
    if np.median(residual) > 0.9:
        return result, np.nan
    units = pixels_per_unit * dt
    camera = (
        np.median(
            np.linalg.norm(
                support @ (transform[:, :2] - np.eye(2)).T + transform[:, 2], axis=1
            )
        )
        / units
    )
    x0, y0, x1, y1 = box
    for i in range(CELLS):
        col, row = i % 2, i // 2
        lx, rx = x0 + (x1 - x0) * col // 2, x0 + (x1 - x0) * (col + 1) // 2
        ty, by = y0 + (y1 - y0) * row // 2, y0 + (y1 - y0) * (row + 1) // 2
        mask = np.zeros_like(background)
        mask[ty:by, lx:rx] = 255
        a, b = tracks(old, new, mask, 40)
        nx, ny, ex, ey = next_box
        inside = (b[:, 0] >= nx) & (b[:, 0] < ex) & (b[:, 1] >= ny) & (b[:, 1] < ey)
        a, b = a[inside], b[inside]
        if len(a) < 4:
            continue
        velocity = (b - (a @ transform[:, :2].T + transform[:, 2])) / units
        speed = np.linalg.norm(velocity, axis=1)
        result[i, :2] = np.quantile(speed, [0.5, 0.75])
        result[i, 2] = np.sqrt(np.mean(speed**2))
        moving = speed > max(0.04, 0.30 / units)
        if moving.sum() >= 3:
            angle = np.arctan2(velocity[moving, 1], velocity[moving, 0]) % (2 * np.pi)
            hist = np.histogram(
                angle, bins=BINS, range=(0, 2 * np.pi), weights=speed[moving]
            )[0]
            result[i, 4:] = hist / hist.sum()
    return result, float(camera)


def extract(source, meta, pose, feature, cfg, tick):
    n = len(pose.pts_ms)
    descriptors = np.full((n, CELLS, WIDTH), np.nan, np.float32)
    camera = np.full(n, np.nan, np.float32)
    boxes = np.full((n, 4), -1, np.int32)
    h, w = meta["height"], meta["width"]
    factor = min(1.0, MAX_EDGE / max(h, w))
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    resize = np.asarray(size) / [w, h]
    wanted = {int(index): i for i, index in enumerate(pose.frame_index)}
    indices = np.unique(np.r_[0, pose.frame_index, len(meta["pts_ms"]) - 1])
    previous = previous_box = None
    detected = getattr(pose, "bbox_xyxy", None)
    with frames(source, meta, preferred_indices=indices) as stream:
        for index, frame in stream:
            if index > pose.frame_index[-1]:
                break
            i = wanted.get(index)
            if i is None:
                continue
            if i % 12 == 0:
                tick(i / n)
            gray = cv2.cvtColor(
                cv2.resize(frame, size, interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            box = (
                body_box(pose.xy[i], pose.valid[i], resize, gray.shape)
                if pose.flags[i] == 0
                else None
            )
            if (
                pose.flags[i] == 0
                and detected is not None
                and np.isfinite(detected[i]).all()
            ):
                roi = np.rint(detected[i] * np.tile(resize, 2)).astype(int)
                roi = np.clip(roi, 0, np.tile(size, 2))
                if (roi[2:] - roi[:2] >= 12).all():
                    box = roi
            if box is not None:
                boxes[i] = box
                if previous_box is not None:
                    dt = (pose.pts_ms[i] - pose.pts_ms[i - 1]) / 1000
                    if 0 < dt <= cfg.gap_ms / 1000:
                        descriptors[i], camera[i] = describe(
                            previous,
                            gray,
                            previous_box,
                            box,
                            feature.scale * factor,
                            dt,
                        )
                        descriptors[i, :, 3] = (
                            descriptors[i, :, 2] - descriptors[i - 1, :, 2]
                        ) / dt
            previous, previous_box = gray, box
    nearest = np.searchsorted(pose.frame_index, feature.frame_index)
    return {
        "flow": descriptors[nearest],
        "camera_speed": camera[nearest],
        "roi_xyxy": boxes[nearest],
        "roi_source": np.asarray(
            "detector_with_joint_fallback" if detected is not None else "visible_joints"
        ),
        "resize_xy": resize,
        "flow_valid": np.isfinite(descriptors[nearest, :, 0]),
    }
