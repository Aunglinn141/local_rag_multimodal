from pathlib import Path
import shutil
import subprocess

import pytest
import numpy as np

from sma.algorithms.catalog import catalog
from sma.services.jobs import Jobs
from sma.settings import defaults
from sma.storage import uid
from sma.verification import fixture


@pytest.fixture
def work():
    parent = Path("runtime/test-runs")
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / uid()
    folder.mkdir()
    try:
        yield folder
    finally:
        shutil.rmtree(folder)


class TestPose:
    __test__ = False

    def __init__(self, cfg):
        self.identity = dict(provider="fixture", device="cpu", version="1", model_hash="fixture-v1")
        self.trace = fixture(frames=32).xy

    def detect(self, image):
        i = min(31, int(image[0, 0, 0]) // 6)
        return self.trace[i : i + 1], np.full((1, 14), 0.98)

    def close(self):
        pass


@pytest.fixture
def jobs(work):
    registry = catalog()
    registry.add("pose", "fixture", "1", TestPose)
    cfg = defaults()
    cfg.pose = "fixture"
    return Jobs(work / "app", cfg, registry)


@pytest.fixture
def video(work):
    path = work / "test.mp4"
    sequence = np.stack([np.full((220, 180, 3), i * 6, np.uint8) for i in range(30)])
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "180x220",
            "-r",
            "15",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=sequence.tobytes(),
        check=True,
    )
    return path
