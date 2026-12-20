"""Compare visible limb directions in a selected person crop with candidate people."""

import logging
import os
import threading
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from ..algorithms.limbs import EDGES, directions, similarities


# Anatomical shoulders, elbows, wrists, hips, knees and ankles in the scoring model's order.
WEIGHT = .30
_load_lock = threading.Lock()


def unpack(blob):
    return np.frombuffer(blob, "<f4").reshape(-1, len(EDGES), 2)


class PoseMatcher:
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.identity = "limbs-v1:" + model.identity["model_hash"]

    def people(self, picture):
        with Image.open(BytesIO(picture)) as image:
            pixels = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        with self.lock:
            points, confidence, boxes = self.model.detect(pixels, include_boxes=True)
        if not len(points):
            return np.empty((0, len(EDGES), 2), np.float32)
        # The crop can contain a bystander at its edge. Prefer the person centered in it.
        height, width = pixels.shape[:2]
        centers = (np.asarray(boxes)[:, :2] + np.asarray(boxes)[:, 2:4]) / (2 * np.array([width, height]))
        order = np.argsort(np.linalg.norm(centers - .5, axis=1))
        return directions(points, confidence >= .45)[order]

    @lru_cache(maxsize=32)
    def query(self, picture):
        return self.people(picture)

    @staticmethod
    def similarity(query, people):
        if not len(query) or not len(people):
            return 0.0
        subject = query[0]
        scores, joint_ok = similarities(subject, people)
        usable = (joint_ok[:, :4].sum(axis=1) >= 2) & (joint_ok[:, 4:].sum(axis=1) >= 2)
        if not np.any(usable):
            return 0.0
        return float(np.max(scores[usable]))


@lru_cache(maxsize=1)
def resident_matcher(folder):
    try:
        from ..algorithms.pose import RTMW
        return PoseMatcher(RTMW(SimpleNamespace(device="cpu"), folder=folder))
    except (ImportError, RuntimeError, OSError) as exc:
        logging.getLogger(__name__).warning("人体关键点比对暂不可用：%s", exc)
        return None


def matcher():
    folder = Path(os.environ.get("SMA_MODELS") or Path(__file__).resolve().parents[2] / "models")
    if all((folder / n).is_file() for n in ("rtmw.onnx", "yolox_tiny.onnx")):
        with _load_lock:
            return resident_matcher(folder.resolve())
    return None
