from dataclasses import dataclass
from typing import Protocol

import numpy as np


# Keep the original body/feet indices stable for stored features and reports.
BODY_JOINTS = tuple(
    f"{side}_{joint}"
    for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toe")
    for side in ("left", "right")
)
HEAD_JOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
LEGACY_JOINTS = BODY_JOINTS + HEAD_JOINTS
DETAIL_JOINTS = tuple(
    f"{side}_{joint}"
    for joint in ("heel", "thumb_tip", "index_tip", "pinky_tip", "mouth_corner")
    for side in ("left", "right")
)
JOINTS = LEGACY_JOINTS + DETAIL_JOINTS
POSE_LAYOUT = "body_hands_feet_face_29_v1"
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = range(len(BODY_JOINTS), len(LEGACY_JOINTS))
LEFT_MOUTH, RIGHT_MOUTH = map(JOINTS.index, ("left_mouth_corner", "right_mouth_corner"))
# Both mappings are in anatomical left/right order. COCO face-54 is the left oral commissure.
RTMW_INDICES = [*range(5, 17), 17, 20, 0, 1, 2, 3, 4, 19, 22, 95, 116, 99, 120, 111, 132, 77, 71]
MEDIAPIPE_INDICES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32,
                     0, 2, 5, 7, 8, 29, 30, 21, 22, 19, 20, 17, 18, 9, 10]
HEAD_EDGES = (
    (LEFT_EAR, LEFT_EYE), (LEFT_EYE, NOSE), (NOSE, RIGHT_EYE),
    (RIGHT_EYE, RIGHT_EAR), (LEFT_EAR, RIGHT_EAR),
    (NOSE, LEFT_MOUTH), (NOSE, RIGHT_MOUTH), (LEFT_MOUTH, RIGHT_MOUTH),
)
EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (0, 6),
    (1, 7),
    (6, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (9, 11),
    (10, 12),
    (11, 13),
)
# Keep the geometry channel's EDGES fixed. Hands and heels extend the drawn skeleton.
LIMB_EDGES = EDGES + tuple(
    (JOINTS.index(f"{side}_{a}"), JOINTS.index(f"{side}_{b}"))
    for side in ("left", "right")
    for a, b in (("ankle", "heel"), ("heel", "toe"), ("wrist", "thumb_tip"),
                 ("wrist", "index_tip"), ("wrist", "pinky_tip"))
)
LIMB_INDICES = tuple(range(len(BODY_JOINTS))) + tuple(range(len(LEGACY_JOINTS), LEFT_MOUTH))
GROUPS = ("upper", "lower", "torso", "trajectory", "smoothness")


@dataclass(frozen=True)
class Metric:
    name: str
    group: str
    unit: str
    joint: int | None
    label: str


METRICS = []
for joint, group, zh in (
    ("shoulder", "upper", "肩"),
    ("elbow", "upper", "肘"),
    ("hip", "lower", "髋"),
    ("knee", "lower", "膝"),
):
    for side, side_zh in (("left", "左"), ("right", "右")):
        name = f"{side}_{joint}"
        METRICS.append(Metric(name, group, "deg", JOINTS.index(name), side_zh + zh + "角度"))
for joint, group, zh in (
    ("wrist", "upper", "腕"),
    ("toe", "lower", "脚尖"),
    ("wrist", "trajectory", "腕轨迹"),
    ("ankle", "trajectory", "踝轨迹"),
):
    for side, side_zh in (("left", "左"), ("right", "右")):
        for axis in "xy":
            name = f"{side}_{joint}"
            METRICS.append(
                Metric(
                    f"{group}_{name}_{axis}",
                    group,
                    "torso",
                    JOINTS.index(name),
                    side_zh + zh + ("水平位置" if axis == "x" else "垂直位置"),
                )
            )
METRICS += [
    Metric("stance", "lower", "torso", None, "双踝间距"),
    Metric("lean", "torso", "deg", None, "躯干倾斜"),
    Metric("hip_dx", "trajectory", "torso", None, "髋中心水平轨迹"),
    Metric("hip_dy", "trajectory", "torso", None, "髋中心垂直轨迹"),
    Metric("relative_speed", "smoothness", "ratio", None, "相对运动速度"),
    Metric("pause", "smoothness", "ratio", None, "停顿"),
    Metric("speed_change", "smoothness", "ratio", None, "速度波动"),
]


@dataclass
class Pose:
    xy: np.ndarray  # [T,K,2] original display pixels
    confidence: np.ndarray
    valid: np.ndarray
    pts_ms: np.ndarray  # relative to first displayed video frame
    flags: np.ndarray  # 0 tracked, 1 absent, 2 ambiguous, 3 identity jump
    frame_index: np.ndarray


@dataclass
class DetectedPose(Pose):
    bbox_xyxy: np.ndarray  # [T,4] original display pixels, NaN when ambiguous


@dataclass
class Features:
    values: np.ndarray
    confidence: np.ndarray
    pts_ms: np.ndarray
    frame_index: np.ndarray
    interpolated: np.ndarray
    scale: float
    facing: float
    coverage: float
    track_ok: bool


class PoseEstimator(Protocol):
    identity: dict

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
    def close(self) -> None: ...


class Uncomparable(ValueError):
    """Normal rejection carrying a user-readable reason."""


class MotionMismatch(Uncomparable):
    status = "INCOMPARABLE"
