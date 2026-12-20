"""Fixed side-view squat analysis shared by reference, uploaded and live video."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..settings import SquatSettings

VERSION = "side-squat-1"
METRICS = ("knee", "hip", "trunk")
LABELS = ("膝屈曲", "髋屈曲", "躯干倾角")
PHASES = {"standing": "站立", "descent": "下降", "bottom": "底部", "ascent": "起身"}
SIDE = np.array([[0, 6, 8, 10], [1, 7, 9, 11]])
BINS = 5


def is_squat(meta):
    mode = meta.get("exercise", "auto")
    return mode == "squat" or (
        mode == "auto"
        and meta["action_id"].strip().casefold()
        in {"squat", "squats", "bodyweight squat", "深蹲", "徒手深蹲"}
    )


def angle(a, b):
    return np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), np.dot(a, b)))


def observation(xy, valid, confidence, flag, side, cfg):
    if flag == 2:
        return None, "画面中有多人"
    if flag == 3:
        return None, "骨架中心位置跳变，跟踪暂时中断"
    usable = valid & np.isfinite(xy).all(axis=1)
    sides = usable[SIDE].all(axis=1)
    if side is None and sides.any():
        side = int(np.argmax(np.where(sides, confidence[SIDE].min(axis=1), -1)))
    if flag or side is None or not sides[side]:
        return None, "肩、髋、膝或踝不可见"
    shoulder, hip, knee, ankle = xy[SIDE[side]].astype(float)
    torso, thigh, shin = shoulder - hip, hip - knee, knee - ankle
    lengths = np.linalg.norm([torso, thigh, shin], axis=1)
    if min(lengths) < 2 or torso[1] >= 0:
        return None, "身体关键点位置不可靠"
    widths = [
        abs(xy[l, 0] - xy[r, 0]) / lengths[0]
        for l, r in ((0, 1), (6, 7))
        if usable[[l, r]].all()
    ]
    if not widths or max(widths) > cfg.max_side_width:
        return None, "请使用固定侧面机位"
    angles = np.array(
        [
            angle(thigh, shin),
            angle(torso, thigh),
            np.degrees(np.arctan2(abs(torso[0]), -torso[1])),
        ]
    )
    return (
        angles,
        (ankle[1] - hip[1]) / sum(lengths[1:]),
        ankle,
        sum(lengths[1:]),
        side,
    ), None


@dataclass
class Repetition:
    times: np.ndarray
    angles: np.ndarray
    peak: int
    bottom_start: int
    bottom_end: int

    @property
    def duration(self):
        return int(self.times[-1] - self.times[0])

    def profile(self):
        # Equal weight per phase regardless of hold time or video frame rate.
        rows = []
        for start, end in (
            (0, self.bottom_start),
            (self.bottom_start, self.bottom_end),
            (self.bottom_end, len(self.times) - 1),
        ):
            grid = np.linspace(self.times[start], self.times[end], BINS)
            rows.append(
                np.column_stack(
                    [np.interp(grid, self.times, column) for column in self.angles.T]
                )
            )
        return np.asarray(rows)


class SquatTracker:
    def __init__(self, cfg, template=None):
        self.cfg = cfg
        self.template = template
        if template:
            self.low, self.high = (np.asarray(template[k]) for k in ("low", "high"))
        self.last_t = self.last_valid = None
        self.repetitions = 0
        self.last_result = None
        self.rejected = []
        self.problems = Counter()
        self.frames = self.valid_frames = 0
        self.reset()

    def reset(self):
        self.phase = "standing"
        self.armed = False
        self.side = self.angles = self.stand_from = self.anchor = None
        self.rows = []
        self.missing_from = None
        self.missing_ms = 0
        self.candidate = self.cue_since = self.cue = None

    def abort(self, reason, t):
        if self.rows:
            self.rejected.append(
                dict(start_ms=self.rows[0][0], end_ms=t, reason=reason)
            )
        self.reset()

    def feedback(self, t):
        if self.template is None or self.phase == "standing":
            self.cue = self.candidate = None
            return
        phase = ("descent", "bottom", "ascent").index(self.phase)
        lo, hi = self.low[phase], self.high[phase]
        # While following a live repetition its final duration is unknown.
        # Match the closest reference knee flexion within the current phase.
        index = int(np.argmin(abs((lo[:, 0] + hi[:, 0]) / 2 - self.angles[0])))
        error = outside(self.angles, lo[index], hi[index])
        severity = abs(error) / self.cfg.tolerances
        j = int(np.argmax(severity))
        candidate = direction(j, error[j]) if severity[j] > 0 else None
        if candidate != self.candidate:
            self.candidate, self.cue_since, self.cue = candidate, t, None
        if candidate and t - self.cue_since >= self.cfg.cue_ms:
            self.cue = candidate

    def update(self, t, xy, valid, confidence, flag=0):
        t = int(t)
        if self.last_t is not None and t <= self.last_t:
            raise ValueError("视频采样时间必须严格递增")
        self.last_t = t
        self.frames += 1
        if self.last_valid is not None and t - self.last_valid > self.cfg.gap_ms:
            self.abort("关键点观测中断", t)
            self.last_valid = None
        obs, reason = observation(xy, valid, confidence, flag, self.side, self.cfg)
        if reason:
            self.problems[reason] += 1
            self.cue = self.candidate = None
            self.stand_from = None
            if self.rows and self.missing_from is None:
                self.missing_from = self.last_valid
            if flag in (2, 3) or reason == "请使用固定侧面机位":
                self.abort(reason, t)
            return None, reason
        self.valid_frames += 1
        if self.missing_from is not None:
            self.missing_ms += t - self.missing_from
            self.missing_from = None
        angles, height, foot, length, side = obs
        dt = t - self.last_valid if self.last_valid is not None else 0
        self.last_valid = t
        previous_knee = self.angles[0] if self.angles is not None else angles[0]
        self.angles = (
            angles
            if self.angles is None
            else self.angles
            + (-np.expm1(-dt / self.cfg.smooth_ms)) * (angles - self.angles)
        )
        knee = self.angles[0]
        row = (t, self.angles.copy())
        cfg = self.cfg
        if self.phase == "standing":
            if knee <= cfg.standing_deg:
                if self.stand_from is None:
                    self.stand_from = t
                if t - self.stand_from >= cfg.dwell_ms or self.armed:
                    self.armed, self.anchor, self.side = (
                        True,
                        (height, foot, length, row),
                        side,
                    )
            elif self.armed and knee >= cfg.descent_deg:
                self.phase = "descent"
                self.rows = [self.anchor[3], row]
                self.deepest = -1.0
                self.deep_since = None
                self.phase_since = t
                self.stand_from = None
            else:
                self.stand_from = None
            return None, None
        self.rows.append(row)
        if t - self.rows[0][0] > cfg.timeout_ms:
            self.abort("动作超时", t)
            return None, "动作超时"
        if np.linalg.norm(foot - self.anchor[1]) / self.anchor[2] > cfg.max_foot_shift:
            self.abort("脚踝移动过大，无法确认固定机位深蹲", t)
            return None, "脚踝移动过大"
        if self.phase == "descent":
            if knee <= cfg.standing_deg:
                self.abort("未达到可识别的底部便返回站立", t)
            else:
                if (
                    knee >= cfg.bottom_deg
                    and self.anchor[0] - height >= cfg.min_hip_drop
                ):
                    self.deepest = max(self.deepest, knee)
                    if self.deep_since is None:
                        self.deep_since = t
                speed = (knee - previous_knee) * 1000 / max(1, dt)
                if (
                    self.deep_since is not None
                    and t - self.deep_since >= cfg.dwell_ms
                    and speed <= cfg.turn_speed_deg_s
                ):
                    self.phase = "bottom"
        elif self.phase == "bottom":
            self.deepest = max(self.deepest, knee)
            if knee <= self.deepest - cfg.reversal_deg:
                self.phase, self.phase_since, self.rising_knee = "ascent", t, knee
        elif knee > self.rising_knee + cfg.reversal_deg:
            self.abort("起身阶段再次明显下蹲", t)
        elif knee <= cfg.standing_deg and t - self.phase_since >= cfg.dwell_ms:
            if self.stand_from is None:
                self.stand_from, self.return_index = t, len(self.rows) - 1
            if t - self.stand_from >= cfg.dwell_ms:
                if 1 - self.missing_ms / (t - self.rows[0][0]) < cfg.min_rep_visibility:
                    self.abort("本次动作的关键阶段可见时间不足", t)
                    return None, "本次动作的关键阶段可见时间不足"
                times, values = zip(*self.rows[: self.return_index + 1])
                values = np.asarray(values)
                peak = int(values[:, 0].argmax())
                near = np.flatnonzero(
                    values[:, 0] >= values[peak, 0] - cfg.reversal_deg / 2
                )
                rep = Repetition(
                    np.asarray(times), values, peak, int(near[0]), int(near[-1])
                )
                self.reset()
                self.armed, self.anchor, self.side = (
                    True,
                    (height, foot, length, row),
                    side,
                )
                self.repetitions += 1
                if self.template:
                    self.last_result = score(rep, self.template, self.cfg)
                return rep, None
        else:
            self.rising_knee = min(self.rising_knee, knee)
            self.stand_from = None
        self.feedback(t)
        return None, None


def analyze(pose, view, cfg, template=None):
    tracker = SquatTracker(cfg, template)
    reps = []
    if view != "side":
        return tracker, reps, "深蹲专项需要固定侧面拍摄"
    for t, xy, mask, conf, flag in zip(
        pose.pts_ms, pose.xy, pose.valid, pose.confidence, pose.flags
    ):
        rep, _ = tracker.update(t, xy, mask, conf, flag)
        if rep:
            reps.append(rep)
    tracker.abort("片段结束时动作未完成", tracker.last_t)
    reason = None
    if not reps:
        if tracker.rejected:
            reason = tracker.rejected[-1]["reason"]
        elif tracker.problems:
            reason = tracker.problems.most_common(1)[0][0]
        else:
            reason = "未观察到从站立下蹲并完整起身的动作"
    return tracker, reps, reason


def build_template(reps, cfg):
    profiles = np.stack([r.profile() for r in reps])
    low, high = np.quantile(profiles, [0.1, 0.9], axis=0)
    distance = abs(profiles - np.median(profiles, axis=0)) / cfg.tolerances
    example = reps[int(distance.mean(axis=(1, 2, 3)).argmin())]
    return dict(
        version=VERSION,
        config=cfg.model_dump(),
        samples=len(reps),
        example=dict(
            start_ms=int(example.times[0]),
            bottom_ms=int(example.times[example.peak]),
            end_ms=int(example.times[-1]),
        ),
        low=(low - cfg.band_deg).round(4).tolist(),
        high=(high + cfg.band_deg).round(4).tolist(),
        duration_ms=float(np.median([r.duration for r in reps])),
    )


def outside(value, low, high):
    return np.minimum(value - low, 0) + np.maximum(value - high, 0)


def direction(j, signed):
    return LABELS[j] + ("大于参考" if signed > 0 else "小于参考")


def score(rep, template, cfg):
    error = outside(rep.profile(), template["low"], template["high"])
    penalties = np.clip(abs(error) / cfg.tolerances, 0, 1)
    components = 100 * (1 - penalties.mean(axis=(0, 1)))
    # Rank sustained departures by multiples of the corresponding tolerance.
    # Score weights aggregate similarity; clipping would tie all severe departures.
    severity = abs(error) / cfg.tolerances
    sustained = np.median(severity, axis=1)
    phase, j = np.unravel_index(sustained.argmax(), sustained.shape)
    i = int(severity[phase, :, j].argmax())
    cue = (
        ("下降", "底部", "起身")[phase] + "时" + direction(j, error[phase, i, j])
        if sustained.max()
        else None
    )
    return dict(
        score=round(float(np.average(components, weights=cfg.weights)), 1),
        subscores=dict(zip(METRICS, components.round(1).tolist())),
        deviation_metric=METRICS[j] if cue else None,
        deviation_direction=("high" if error[phase, i, j] > 0 else "low")
        if cue
        else None,
        deviation_deg=round(float(error[phase, i, j]), 1) if cue else 0.0,
        deviation=cue,
        duration_ms=rep.duration,
        start_ms=int(rep.times[0]),
        end_ms=int(rep.times[-1]),
        bottom_ms=int(rep.times[rep.peak]),
        bottom_start_ms=int(rep.times[rep.bottom_start]),
        bottom_end_ms=int(rep.times[rep.bottom_end]),
        tempo_ratio=round(rep.duration / template["duration_ms"], 2),
    )


def assess(pose, meta, refmeta, template, ref_reason):
    if not template or template.get("version") != VERSION:
        cause = ref_reason or "请用侧面完整深蹲示范新建参考版本"
        reason = "参考视频：" + cause
    elif any(meta[k] != refmeta[k] for k in ("action_id", "view", "side")):
        reason = "声明的动作、视角或左右方向与模板不一致"
    else:
        reason = None
    results, incomplete, coverage = [], [], 0.0
    if not reason:
        cfg = SquatSettings.model_validate(template["config"])
        tracker, reps, reason = analyze(pose, meta["view"], cfg)
        results = [score(r, template, cfg) for r in reps]
        incomplete = tracker.rejected
        coverage = tracker.valid_frames / max(1, tracker.frames)
    subscores = (
        {
            k: round(sum(r["subscores"][k] for r in results) / len(results), 1)
            for k in METRICS
        }
        if results
        else {}
    )
    return dict(
        score_status="scored" if results else "not_scorable",
        reason=reason,
        events=[],
        score=round(sum(r["score"] for r in results) / len(results), 1)
        if results
        else None,
        subscores=subscores,
        quality=dict(valid_coverage=coverage, comparable=bool(results)),
        squat=dict(
            reference_example=template.get("example") if template else None,
            version=VERSION,
            count=len(results),
            repetitions=results,
            incomplete=incomplete,
        ),
    )
