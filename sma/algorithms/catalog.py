from . import alignment, features, pose, scoring
from ..media import render
from ..services.resources import Adaptive
from ..settings import Registry


def catalog():
    r = Registry()
    for stage, name, impl in [
        ("pose", "rtmw", pose.RTMW),
        ("pose", "mediapipe", pose.MediaPipe),
        ("pose", "mediapipe_lite", pose.MediaPipe),
        ("tracker", "single_subject", pose.SingleSubject),
        ("sampling", "pts_uniform", features.uniform_samples),
        ("normalization", "torso_scale", features.normalize),
        ("smoothing", "ema", features.ema),
        ("smoothing", "one_euro", features.one_euro),
        ("smoothing", "savgol", features.savgol),
        ("smoothing", "none", lambda values, pts, cfg: values),
        ("features", "body_feet_v1", features.extract),
        ("alignment", "masked_dtw", alignment.align),
        ("scoring", "weighted_similarity", scoring.score),
        ("correction", "threshold_events", scoring.events),
        ("render", "opencv", render),
        ("resources", "adaptive", Adaptive),
    ]:
        r.add(stage, name, "1.0", impl)
    return r
