"""Isolated MediaPipe runtime, started only by the local estimator adapter."""

import hashlib
import json
from pathlib import Path
import struct
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.framework import calculator_pb2
from mediapipe.python.solution_base import SolutionBase


def send(obj):
    sys.stdout.buffer.write((json.dumps(obj) + "\n").encode())
    sys.stdout.buffer.flush()


def people_landmarks(model, rgb, result, indices):
    height, width = rgb.shape[:2]
    detections = result.pose_detections or []
    poses, scores = [], []
    for detection in detections:
        x0, y0, x1, y1 = 0, 0, width, height
        landmarks = result.pose_landmarks
        if len(detections) > 1:
            # The detector exposes all candidates, while the landmark graph
            # selects one. Process each candidate's body region separately.
            loc = detection.location_data
            if len(loc.relative_keypoints) >= 2:
                hip, extent = loc.relative_keypoints[:2]
                cx, cy = hip.x * width, hip.y * height
                radius = 1.25 * np.hypot(extent.x * width - cx, extent.y * height - cy)
            else:
                box = loc.relative_bounding_box
                cx, cy = (box.xmin + box.width / 2) * width, (box.ymin + box.height / 2) * height
                radius = 1.5 * max(box.width * width, box.height * height)
            x0, y0 = max(0, int(cx - radius)), max(0, int(cy - radius))
            x1, y1 = min(width, int(cx + radius + 1)), min(height, int(cy + radius + 1))
            if x1 <= x0 or y1 <= y0:
                continue
            landmarks = model.process(input_data={"image": np.ascontiguousarray(rgb[y0:y1, x0:x1])}).pose_landmarks
        if landmarks:
            points = [landmarks.landmark[k] for k in indices]
            poses.append([[x0 + p.x * (x1 - x0), y0 + p.y * (y1 - y0)] for p in points])
            scores.append([p.visibility for p in points])
    return {"xy": poses, "confidence": scores}


def main():
    modules = Path(mp.__file__).parent / "modules"
    graph = calculator_pb2.CalculatorGraphConfig.FromString(
        (modules / "pose_landmark/pose_landmark_cpu.binarypb").read_bytes()
    )
    graph.output_stream.append("DETECTIONS:pose_detections")
    files = [
        modules / "pose_landmark/pose_landmark_full.tflite",
        modules / "pose_detection/pose_detection.tflite",
    ]
    with SolutionBase(
        graph_config=graph,
        side_inputs=dict(
            use_prev_landmarks=False,
            model_complexity=1,
            smooth_landmarks=False,
            enable_segmentation=False,
            smooth_segmentation=False,
        ),
        outputs=["pose_detections", "pose_landmarks"],
    ) as model:
        send(
            dict(
                provider="mediapipe",
                version=mp.__version__,
                device="cpu",
                model_hash=hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest(),
            )
        )
        indices = json.loads(sys.argv[1])
        while header := sys.stdin.buffer.read(4):
            (size,) = struct.unpack("<I", header)
            all_people = bool(size >> 31)
            size &= 0x7fffffff
            frame = cv2.imdecode(
                np.frombuffer(sys.stdin.buffer.read(size), np.uint8), cv2.IMREAD_COLOR
            )
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = model.process(input_data={"image": rgb})
            if all_people:
                send(people_landmarks(model, rgb, result, indices))
                continue
            people = len(result.pose_detections or [])
            if people != 1 or not result.pose_landmarks:
                send({"count": people if people > 1 else 0})
                continue
            points = result.pose_landmarks.landmark
            send(
                {
                    "count": 1,
                    "xy": [
                        [points[k].x * frame.shape[1], points[k].y * frame.shape[0]]
                        for k in indices
                    ],
                    "confidence": [points[k].visibility for k in indices],
                }
            )


if __name__ == "__main__":
    main()
