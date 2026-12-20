"""Local Pose Landmarker Lite worker using the same wire format as mp_worker."""

import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


def send(data):
    print(json.dumps(data), flush=True)


def main():
    path = Path(sys.argv[1])
    stream = sys.argv[2] == "video"
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(path.resolve()), delegate=BaseOptions.Delegate.CPU
        ),
        running_mode=vision.RunningMode.VIDEO if stream else vision.RunningMode.IMAGE,
        num_poses=2,
        output_segmentation_masks=False,
    )
    ids = json.loads(sys.argv[3])
    with vision.PoseLandmarker.create_from_options(opts) as model:
        send(
            dict(
                provider="mediapipe_lite",
                version=mp.__version__,
                device="cpu",
                model_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        previous = 0
        while header := sys.stdin.buffer.read(4):
            (size,) = struct.unpack("<I", header)
            packet = sys.stdin.buffer.read(size & 0x7FFFFFFF)
            frame = cv2.imdecode(np.frombuffer(packet, np.uint8), cv2.IMREAD_COLOR)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            previous = max(previous + 1, time.perf_counter_ns() // 1_000_000)
            result = (
                model.detect_for_video(image, previous)
                if stream
                else model.detect(image)
            )
            people = result.pose_landmarks
            xy = [
                [[p[i].x * image.width, p[i].y * image.height] for i in ids]
                for p in people
            ]
            confidence = [
                [min(p[i].visibility, p[i].presence) for i in ids] for p in people
            ]
            if size >> 31:
                send(dict(xy=xy, confidence=confidence))
            elif len(people) == 1:
                send(dict(count=1, xy=xy[0], confidence=confidence[0]))
            else:
                send(dict(count=len(people)))


if __name__ == "__main__":
    main()
