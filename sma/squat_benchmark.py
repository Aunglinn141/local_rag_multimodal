"""Replay a local recording at camera speed through the actual live inference path."""

import argparse
import json
import threading
import time

import cv2
import numpy as np

from .algorithms.catalog import catalog
from .services.live import CameraSession
from .settings import defaults


class Replay:
    def __init__(self, path, start_s):
        self.video = cv2.VideoCapture(str(path))
        self.video.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
        self.period = 1 / max(1.0, self.video.get(cv2.CAP_PROP_FPS))
        self.next = time.perf_counter()

    def isOpened(self):
        return self.video.isOpened()

    def set(self, *args):
        return False

    def read(self):
        time.sleep(max(0.0, self.next - time.perf_counter()))
        self.next = max(time.perf_counter(), self.next) + self.period
        return self.video.read()

    def release(self):
        self.video.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument(
        "--provider",
        choices=["mediapipe", "mediapipe_lite", "rtmw"],
        default="mediapipe_lite",
    )
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--start", type=float, default=0)
    p.add_argument(
        "--frames", type=int, default=120, choices=range(10, 121), metavar="10..120"
    )
    args = p.parse_args()
    cfg = defaults()
    cfg.pose, cfg.device = args.provider, args.device
    session = CameraSession(
        cfg,
        None,
        catalog().get(cfg, "pose"),
        threading.Lock(),
        capture=lambda _: Replay(args.video, args.start),
    )
    session.start()
    seq, start, cpu = 0, None, []
    try:
        while True:
            item = session.poll(seq, 0)
            if item.get("stopped"):
                raise SystemExit(item.get("error") or "视频长度不足")
            if item.get("waiting"):
                continue
            seq = item["seq"]
            if seq >= 5 and start is None:
                start = (seq, time.perf_counter(), item["dropped"])
            elif start:
                cpu.append(item["cpu_percent"])
                if seq - start[0] >= args.frames:
                    print(
                        json.dumps(
                            dict(
                                provider=cfg.pose,
                                frames=seq - start[0],
                                processed_fps=round(
                                    (seq - start[0]) / (time.perf_counter() - start[1]), 2
                                ),
                                feedback_ready_p95_ms=item["feedback_p95_ms"],
                                system_cpu_percent=round(float(np.mean(cpu)), 1),
                                dropped=item["dropped"] - start[2],
                            ),
                            indent=2,
                        )
                    )
                    break
    finally:
        session.stop()
        for thread in session.threads:
            thread.join(timeout=3)


if __name__ == "__main__":
    main()
