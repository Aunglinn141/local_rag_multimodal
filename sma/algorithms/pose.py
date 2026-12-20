import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .schema import DetectedPose, JOINTS, MEDIAPIPE_INDICES, Pose, RTMW_INDICES
from ..media import frames


CONTRAST_VERSION = "luma-rescue-v1"


def enhance_bright(frame):
    """Retry only bright, low-contrast scenes. Never change the playback pixels."""
    stride = max(1, max(frame.shape[:2]) // 192)
    sample = cv2.cvtColor(frame[::stride, ::stride], cv2.COLOR_BGR2GRAY)
    low, mid, high = np.percentile(sample, (5, 50, 95))
    if mid < 155 or high - low > 105 or high - low < 3:
        return None
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    # Limit the gain so noise on an almost white wall cannot dominate the input.
    gain = min(3.0, 175.0 / (high - low))
    lut = np.clip((np.arange(256) - high) * gain + 235, 0, 255).astype(np.uint8)
    yuv[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
        cv2.LUT(yuv[:, :, 0], lut)
    )
    return cv2.cvtColor(yuv, cv2.COLOR_YCrCb2BGR)


def body_support(result, threshold):
    points, scores = result
    if len(points) != 1:
        return 0
    valid = np.isfinite(points[0, :12]).all(axis=1) & (scores[0, :12] >= threshold)
    return int(valid.sum() + valid[[0, 1, 6, 7]].sum())


class ModelUnavailable(RuntimeError):
    pass


class MediaPipe:
    def __init__(self, cfg, *, live=False):
        self.live = live
        self.threshold = cfg.confidence_min
        self.provider = cfg.pose
        if cfg.device == "cuda":
            raise ModelUnavailable("MediaPipe 适配器需要 CPU 或 auto")
        python = os.environ.get("SMA_MP_PYTHON", sys.executable)
        command = [python, "-u", str(Path(__file__).with_name("mp_worker.py"))]
        if cfg.pose == "mediapipe_lite":
            weights = Path(os.environ.get("SMA_MODELS", "models")) / "pose_landmarker_lite.task"
            if not weights.is_file():
                raise ModelUnavailable("缺少 Pose Lite 权重，请运行 python app.py lite-model")
            command = [python, "-u", str(Path(__file__).with_name("lite_worker.py")), str(weights),
                       "video" if live else "image"]
        command.append(json.dumps(MEDIAPIPE_INDICES))
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            self.identity = self.read()
            self.identity.update(source_layout="BlazePose-33", joint_indices=MEDIAPIPE_INDICES,
                                 output_joints=list(JOINTS))
            self.detect(np.zeros((240, 320, 3), np.uint8))
        except Exception:
            self.close()
            raise

    def read(self):
        timer = threading.Timer(45, self.process.kill)
        timer.start()
        try:
            line = self.process.stdout.readline()
            if not line:
                if self.provider == "mediapipe_lite":
                    raise ModelUnavailable("Pose Lite 未启动，请核对官方 .task 权重和 SMA_MP_PYTHON 的 MediaPipe Tasks 环境")
                raise ModelUnavailable(
                    "MediaPipe 未启动，请检查 SMA_MP_PYTHON 及 mediapipe 0.10.21"
                )
            return json.loads(line)
        finally:
            timer.cancel()

    def _request(self, frame, all_people):
        # Both transports preserve the exact input pixels. Skip PNG compression on a live local pipe.
        if self.live:
            ok, packet = cv2.imencode(".bmp", frame)
        else:
            ok, packet = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ModelUnavailable("推理帧编码失败")
        self.process.stdin.write(struct.pack("<I", packet.nbytes | (int(all_people) << 31)))
        self.process.stdin.write(packet.tobytes())
        self.process.stdin.flush()
        return self.read()

    def detect_people(self, frame):
        r = self._request(frame, True)
        return (np.asarray(r["xy"]).reshape(-1, len(JOINTS), 2),
                np.asarray(r["confidence"]).reshape(-1, len(JOINTS)))

    def _detect(self, frame):
        r = self._request(frame, False)
        count = r["count"]
        if count != 1:
            return np.full((count, len(JOINTS), 2), np.nan), np.zeros((count, len(JOINTS)))
        return np.array([r["xy"]]), np.array([r["confidence"]])

    def detect(self, frame):
        result = self._detect(frame)
        if self.live or len(result[0]) > 1 or body_support(result, self.threshold) >= 15:
            return result
        enhanced = enhance_bright(frame)
        if enhanced is not None:
            retry = self._detect(enhanced)
            if body_support(retry, self.threshold) > body_support(result, self.threshold):
                return retry
        return result

    def close(self):
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


class RTMW:
    joint_indices = RTMW_INDICES
    def __init__(self, cfg, *, folder=None):
        self.threshold = getattr(cfg, "confidence_min", 0.5)
        folder = Path(folder or os.environ.get("SMA_MODELS", "models"))
        files = [folder / "yolox_tiny.onnx", folder / "rtmw.onnx"]
        if not all(f.is_file() for f in files):
            raise ModelUnavailable(
                "缺少 RTMW 权重，请运行 python -m sma models，或选择 MediaPipe 配置"
            )
        try:
            import onnxruntime as ort
            import rtmlib
            from importlib.metadata import version
        except ImportError as e:
            raise ModelUnavailable("请安装 rtmlib 与 ONNX Runtime") from e
        devices = ["cuda", "cpu"] if cfg.device == "auto" else [cfg.device]
        last = None
        for device in devices:
            try:
                ep = {"cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}[device]
                if ep not in ort.get_available_providers():
                    raise RuntimeError(ep)
                if device == "cuda" and os.name == "nt" and hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
                self.model = rtmlib.Wholebody(
                    det=str(files[0]),
                    det_input_size=(416, 416),
                    pose=str(files[1]),
                    pose_input_size=(192, 256),
                    backend="onnxruntime",
                    device=device,
                )
                # Exercise BOTH networks even when a blank frame has no person.
                sample = np.zeros((256, 192, 3), np.uint8)
                started = time.perf_counter()
                self.model.det_model(sample)
                xy, _ = self.model.pose_model(
                    sample, bboxes=np.array([[0, 0, 192, 256]], dtype=np.float32)
                )
                if xy.shape[1] != 133 or any(
                    net.session.get_providers()[0] != ep
                    for net in (self.model.det_model, self.model.pose_model)
                ):
                    raise RuntimeError("模型布局或执行提供器不匹配")
                combined = hashlib.sha256()
                for file in files:
                    with file.open("rb") as weights:
                        digest = hashlib.sha256()
                        for block in iter(lambda: weights.read(1024 * 1024), b""):
                            digest.update(block)
                        combined.update(digest.digest())
                self.identity = dict(
                    provider="rtmw",
                    source_layout="COCO-WholeBody-133",
                    joint_indices=self.joint_indices,
                    output_joints=list(JOINTS),
                    version=version("rtmlib"),
                    runtime=ort.__version__,
                    device=device,
                    execution_provider=ep,
                    warmup_ms=round((time.perf_counter() - started) * 1000),
                    model_hash=combined.hexdigest(),
                )
                return
            except Exception as e:
                last = e
        raise ModelUnavailable(f"RTMW 执行提供器验证失败 ({cfg.device}): {last}")

    def _boxes(self, frame):
        boxes = self.model.det_model(frame)
        if not len(boxes):
            enhanced = enhance_bright(frame)
            if enhanced is not None:
                return enhanced, self.model.det_model(enhanced), True
        return frame, boxes, False

    def _estimate(self, frame, boxes, enhanced):
        result = self._keypoints(frame, boxes)
        threshold = getattr(self, "threshold", 0.5)
        if not enhanced and len(boxes) == 1 and body_support(result, threshold) < 15:
            retry = enhance_bright(frame)
            if retry is not None:
                # Keep the original box and the entire better pose. Do not mix joints.
                other = self._keypoints(retry, boxes)
                if body_support(other, threshold) > body_support(result, threshold):
                    return other
        return result

    def detect(self, frame, *, include_boxes=False):
        frame, boxes, enhanced = self._boxes(frame)
        result = self._estimate(frame, boxes, enhanced)
        return (*result, boxes) if include_boxes else result

    def _keypoints(self, frame, boxes):
        if not len(boxes):
            return np.empty((0, len(JOINTS), 2)), np.empty((0, len(JOINTS)))
        points, scores = self.model.pose_model(frame, bboxes=boxes)
        ids = self.joint_indices
        return points[:, ids], scores[:, ids]

    def detect_sequence(self, samples, *, include_boxes=False):
        # Each ONNX session has a single caller. Read and detect at most one frame ahead.
        def next_boxes():
            sample = next(samples, None)
            if sample is not None:
                index, frame = sample
                return index, *self._boxes(frame)
            return None

        with ThreadPoolExecutor(max_workers=1) as reader:
            pending = reader.submit(next_boxes)
            while (item := pending.result()) is not None:
                index, frame, boxes, enhanced = item
                pending = reader.submit(next_boxes)
                result = self._estimate(frame, boxes, enhanced)
                yield index, frame.shape, (*result, boxes) if include_boxes else result

    def close(self):
        self.model = None


class SingleSubject:
    def __init__(self):
        self.center = None
        self.size = None

    def select(self, points, confidence, shape, threshold, time_ms=None, box=None):
        if len(points) != 1:
            dimensions = np.shape(confidence)
            joint_count = dimensions[1] if len(dimensions) == 2 else len(JOINTS)
            xy = np.full((joint_count, 2), np.nan, np.float32)
            conf = np.zeros(joint_count, np.float32)
            valid = np.zeros(joint_count, bool)
            return xy, conf, valid, 2 if len(points) else 1
        xy, conf = points[0].astype(np.float32), confidence[0].astype(np.float32)
        h, w = shape[:2]
        valid = (
            (conf >= threshold)
            & np.isfinite(xy).all(axis=1)
            & (xy[:, 0] >= 0)
            & (xy[:, 0] < w)
            & (xy[:, 1] >= 0)
            & (xy[:, 1] < h)
        )
        if valid[[0, 1, 6, 7]].all():
            center = xy[[6, 7]].mean(axis=0)
            size = np.linalg.norm(xy[[0, 1]].mean(axis=0) - center)
            jump = self.center is not None and np.linalg.norm(
                center - self.center
            ) > 1.2 * max(2, self.size)
            if time_ms is not None:
                if box is None:
                    box = np.r_[xy[valid].min(axis=0), xy[valid].max(axis=0)]
                if self.center is not None:
                    dt = max(1, time_ms - self.time_ms)
                    shift = self.velocity * min(dt, 250)
                    predicted = self.box + np.tile(shift, 2)
                    intersection = np.maximum(
                        0,
                        np.minimum(predicted[2:], box[2:])
                        - np.maximum(predicted[:2], box[:2]),
                    ).prod()
                    union = (
                        np.prod(box[2:] - box[:2])
                        + np.prod(predicted[2:] - predicted[:2])
                        - intersection
                    )
                    jump = intersection / max(1, union) < 0.10 and np.linalg.norm(
                        center - self.center - shift
                    ) > 1.2 * max(size, self.size, 2)
                    if not jump:
                        self.velocity = (
                            0.5 * self.velocity + 0.5 * (center - self.center) / dt
                        )
                else:
                    self.velocity = np.zeros(2)
                if not jump:
                    self.box, self.time_ms = box, time_ms
            if jump:
                return xy, conf, np.zeros_like(valid), 3
            self.center, self.size = center, size
        return xy, conf, valid, 0 if valid[:12].sum() >= 6 else 1


def extract_pose(
    source, meta, start, end, model, cfg, registry, tick, *, reacquire=False
):
    pts = np.asarray(meta["pts_ms"], np.int64)
    indices = registry.get(cfg, "sampling")(pts, cfg.fps, start, end)
    wanted = set(indices)
    tracker = registry.get(cfg, "tracker")()
    rows = []
    include_boxes = isinstance(model, RTMW) and cfg.motion_profile == "multichannel_v1"
    observed_boxes = []
    with frames(source, meta, preferred_indices=indices) as stream:

        def samples():
            count = 0
            for index, frame in stream:
                if index in wanted:
                    tick(count / len(indices))
                    count += 1
                    yield index, frame
                elif index % 30 == 0:
                    tick(count / len(indices))

        if isinstance(model, RTMW) and model.identity["device"] == "cuda":
            detections = model.detect_sequence(samples(), include_boxes=include_boxes)
        elif include_boxes:
            detections = (
                (i, f.shape, model.detect(f, include_boxes=True)) for i, f in samples()
            )
        else:
            detections = ((i, f.shape, model.detect(f)) for i, f in samples())
        try:
            for index, shape, result in detections:
                points, scores = result[:2]
                box = None
                if include_boxes and len(result[2]) == 1:
                    candidate = np.asarray(result[2][0], dtype=np.float32)[:4]
                    if np.isfinite(candidate).all() and np.all(
                        candidate[2:] > candidate[:2]
                    ):
                        box = candidate
                if include_boxes:
                    observed_boxes.append(
                        box if box is not None else np.full(4, np.nan, np.float32)
                    )
                timing = (
                    {"time_ms": int(pts[index]), "box": box}
                    if cfg.motion_profile == "multichannel_v1"
                    and type(tracker) is SingleSubject
                    else {}
                )
                rows.append(
                    tracker.select(points, scores, shape, cfg.confidence_min, **timing)
                )
                if reacquire and rows[-1][-1] == 3:
                    # Keep the identity-change flag in the trace, then track the new shot.
                    tracker = registry.get(cfg, "tracker")()
        finally:
            detections.close()
    xy, conf, valid, flags = map(np.asarray, zip(*rows))
    if cfg.motion_profile == "multichannel_v1" and len(xy) >= 3:
        # Mask an isolated jump only when both neighbors agree and belong to
        # the same uninterrupted track. Retain raw detector coordinates.
        torso = np.linalg.norm(xy[:, :2].mean(axis=1) - xy[:, 6:8].mean(axis=1), axis=1)
        reliable = valid[:, [0, 1, 6, 7]].all(axis=1) & (torso > 2)
        if reliable.any():
            scale = np.median(torso[reliable])
            left = np.linalg.norm(xy[1:-1] - xy[:-2], axis=2)
            right = np.linalg.norm(xy[1:-1] - xy[2:], axis=2)
            neighbors = np.linalg.norm(xy[:-2] - xy[2:], axis=2)
            sampled_pts = pts[indices]
            ok = (
                (flags[:-2] == 0)
                & (flags[1:-1] == 0)
                & (flags[2:] == 0)
                & (sampled_pts[2:] - sampled_pts[:-2] <= 2 * cfg.gap_ms)
            )
            outlier = (np.minimum(left, right) > 0.8 * scale) & (
                neighbors < 0.25 * scale
            )
            valid[1:-1] &= ~(outlier & valid[:-2] & valid[2:] & ok[:, None])
    if include_boxes:
        return DetectedPose(
            xy, conf, valid, pts[indices], flags, indices, np.asarray(observed_boxes)
        )
    return Pose(xy, conf, valid, pts[indices], flags, indices)
