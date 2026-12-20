import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .algorithms.schema import GROUPS, METRICS


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Positive = Annotated[float, Field(gt=0)]
Fraction = Annotated[float, Field(gt=0, le=1)]


class Scale(StrictModel):
    unit: Literal["deg", "torso", "ratio"]
    value: Positive
    coverage: Fraction = 0.7
    weight: Positive = 1


class SquatSettings(StrictModel):
    standing_deg: Positive = 22
    descent_deg: Positive = 32
    bottom_deg: Positive = 65
    reversal_deg: Positive = 7
    turn_speed_deg_s: Positive = 18
    min_hip_drop: Fraction = 0.12
    max_side_width: Fraction = 0.55
    max_foot_shift: Fraction = 0.32
    min_rep_visibility: Fraction = 0.85
    smooth_ms: Positive = 70
    dwell_ms: int = Field(120, ge=50)
    gap_ms: int = Field(250, ge=80)
    timeout_ms: int = Field(12000, gt=500)
    cue_ms: int = Field(250, ge=50)
    # Knee flexion, hip flexion, trunk tilt. All three tolerances are in degrees.
    tolerances: tuple[Positive, Positive, Positive] = (24, 24, 16)
    weights: tuple[Positive, Positive, Positive] = (0.4, 0.35, 0.25)
    band_deg: Positive = 4

    @model_validator(mode="after")
    def thresholds(self):
        if not self.standing_deg < self.descent_deg < self.bottom_deg < 180:
            raise ValueError("深蹲阶段角度必须按站立、下降、底部递增")
        if self.timeout_ms <= 3 * self.dwell_ms:
            raise ValueError("单次动作超时需长于阶段确认时间")
        return self


class Settings(StrictModel):
    schema_version: Literal[1] = 1
    pose: str = "rtmw"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    tracker: str = "single_subject"
    sampling: str = "pts_uniform"
    normalization: str = "torso_scale"
    smoothing: str = "ema"
    features: str = "body_feet_v1"
    alignment: str = "masked_dtw"
    scoring: str = "weighted_similarity"
    correction: str = "threshold_events"
    render: str = "opencv"
    resources: str = "adaptive"
    fps: int = Field(15, ge=5, le=30)
    confidence_min: Fraction = 0.5
    taichi_skeleton_weight: float = Field(0.7, gt=0, lt=1)
    taichi_form_weight: float = Field(0.5, ge=0, le=1)
    taichi_witness_margin: float = Field(0.06, ge=0, le=1)
    motion_profile: Literal["skeleton", "multichannel_v1"] = "skeleton"
    squat: SquatSettings = Field(default_factory=SquatSettings)
    coverage_min: Fraction = 0.8
    gap_ms: int = Field(180, ge=40, le=500)
    smooth_ms: Positive = 65
    one_euro_min_hz: Positive = 1.0
    one_euro_beta: float = Field(.05, ge=0)
    one_euro_derivative_hz: Positive = 1.0
    savgol_window_ms: int = Field(400, ge=100, le=2000)
    savgol_degree: int = Field(2, ge=1, le=3)
    progress_window: Fraction = 0.20
    max_run: int = Field(3, ge=1, le=8)
    common_min: Fraction = 0.55
    phase_limit: Positive = 1.80
    sustained_ms: int = Field(650, ge=100)
    event_ratio: Positive = 0.65
    event_ms: int = Field(300, ge=50)
    merge_ms: int = Field(120, ge=0)
    trim: float = Field(0.05, ge=0, lt=0.4)
    line_width: int = Field(3, ge=1, le=10)
    highlight_bgr: tuple[int, int, int] = (40, 140, 246)
    weights: dict[str, Positive]
    alignment_scales: dict[str, Scale]
    tolerances: dict[str, Scale]

    def filter_parameters(self):
        if self.smoothing=="one_euro":
            return dict(
                min_hz=self.one_euro_min_hz,
                beta=self.one_euro_beta,
                derivative_hz=self.one_euro_derivative_hz,
            )
        if self.smoothing == "savgol":
            return dict(window_ms=self.savgol_window_ms, degree=self.savgol_degree)
        return {"time_constant_ms": self.smooth_ms} if self.smoothing == "ema" else {}

    @model_validator(mode="after")
    def profiles(self):
        if (
            self.smoothing == "savgol"
            and 2 * max(1, round(self.savgol_window_ms * self.fps / 2000)) + 1
            <= self.savgol_degree
        ):
            raise ValueError("Savitzky–Golay 窗口采样点数必须大于多项式阶数")
        if any(channel < 0 or channel > 255 for channel in self.highlight_bgr):
            raise ValueError("标注颜色通道需在 0–255 内")
        if set(self.weights) != set(GROUPS):
            raise ValueError("需要五个分项权重")
        for profile in (self.alignment_scales, self.tolerances):
            if set(profile) != {m.name for m in METRICS}:
                raise ValueError("每个指标需要独立配置")
            if any(profile[m.name].unit != m.unit for m in METRICS):
                raise ValueError("指标单位不匹配")
        return self


def defaults():
    source = Path(__file__).parents[1] / "config" / "default.yaml"
    data = yaml.safe_load(source.read_text(encoding="utf8"))
    for key in ("alignment_scales", "tolerances"):
        units = data.pop(key)
        data[key] = {m.name: {"value": units[m.unit], "unit": m.unit} for m in METRICS}
    if override := os.environ.get("SMA_CONFIG"):
        data.update(yaml.safe_load(Path(override).read_text(encoding="utf8")) or {})
    return Settings(**data)


class Registry:
    def __init__(self):
        self.entries = {}

    def add(self, stage, name, version, implementation):
        key = (stage, name)
        if key in self.entries:
            raise ValueError(key)
        self.entries[key] = (version, implementation)

    def get(self, config, stage):
        return self.entries[stage, getattr(config, stage)][1]

    def versions(self, config):
        chosen = {}
        for stage in sorted({key[0] for key in self.entries}):
            name = getattr(config, stage)
            if (stage, name) not in self.entries:
                raise ValueError(f"未注册的算法 {stage}/{name}")
            chosen[stage] = f"{name}@{self.entries[stage, name][0]}"
        return chosen
