import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sma.algorithms import squat
from sma.algorithms.schema import Pose
from sma.api import create_app
from sma.services.live import CameraSession
from sma.settings import SquatSettings
from sma.squat_evaluation import evaluate, trajectory

CFG = SquatSettings()
META = dict(action_id="深蹲", view="side", side="neutral")


def template():
    _, reps, reason = squat.analyze(trajectory(), "side", CFG)
    assert reason is None
    return squat.build_template(reps, CFG)


def test_repetitions_phase_scores_and_tempo():
    ref = template()
    result = squat.assess(trajectory(repeats=2), META, META, ref, None)
    assert result["squat"]["count"] == 2 and result["score"] == 100
    rep = result["squat"]["repetitions"][0]
    assert (
        rep["start_ms"]
        < rep["bottom_start_ms"]
        <= rep["bottom_ms"]
        <= rep["bottom_end_ms"]
        < rep["end_ms"]
    )
    slow = squat.assess(trajectory(pace=1.5), META, META, ref, None)
    assert slow["score"] > 96
    assert slow["squat"]["repetitions"][0]["tempo_ratio"] > 1.3
    forward = squat.assess(trajectory(trunk=55), META, META, ref, None)
    assert forward["score"] < slow["score"] and forward["subscores"]["trunk"] < 85
    assert forward["squat"]["repetitions"][0]["deviation"]


@pytest.mark.parametrize(
    "case",
    ["front", "no_standing", "cut", "shallow", "lost", "several", "shift", "still"],
)
def test_rejects_unsupported_and_partial(case):
    pose = trajectory(
        depth={"shallow": 0.45, "still": 0}.get(case, 1.0),
        width=65 if case == "front" else 3,
    )
    if case == "cut":
        pose = Pose(**{k: v[:45] for k, v in vars(pose).items()})
    if case == "no_standing":
        pose = Pose(**{k: v[40:] for k, v in vars(pose).items()})
    if case == "lost":
        pose.valid[36:50] = False
    if case == "several":
        pose.flags[40] = 2
    if case == "shift":
        pose.xy[40:, :, 0] += 60
    result = squat.assess(pose, META, META, template(), None)
    assert result["score"] is None and result["reason"]
    assert result["squat"]["count"] == 0


def test_mirror_scale_timestamps_and_live_cue():
    ref = template()
    pose = trajectory(trunk=58, repeats=2)
    pose.xy[:, :, 0] *= -1
    pose.xy *= 2
    tracker = squat.SquatTracker(CFG, ref)
    cues = []
    for t, xy, valid, conf in zip(pose.pts_ms, pose.xy, pose.valid, pose.confidence):
        tracker.update(t, xy, valid, conf)
        if tracker.cue:
            cues.append(tracker.cue)
    assert tracker.repetitions == 2 and tracker.last_result["deviation"] and cues
    with pytest.raises(ValueError):
        tracker.update(pose.pts_ms[-1], xy, valid, conf)
    tracker.update(pose.pts_ms[-1] + 50, xy, valid, conf, 2)
    assert tracker.cue is None


def test_repeated_short_occlusions_and_recovery_after_interruption():
    pose = trajectory(repeats=2)
    pose.valid[27:58:3] = False
    report = squat.assess(pose, META, META, template(), None)
    assert report["squat"]["count"] == 1
    assert "可见时间不足" in report["squat"]["incomplete"][0]["reason"]
    assert report["squat"]["repetitions"][0]["start_ms"] > 3000


def test_frozen_settings_and_declared_view():
    ref = template()
    assert (
        squat.assess(trajectory(), META | {"view": "front"}, META, ref, None)["score"]
        is None
    )
    mirror = trajectory()
    mirror.xy[:, :, 0] *= -2
    mirror.xy[:, :, 1] *= 2
    report = squat.assess(mirror, META, META, ref, None)
    assert (
        report["score"] == 100 and report["squat"]["reference_example"]["bottom_ms"] > 0
    )


def test_reference_upload_and_assessment_share_phase_template(jobs):
    class Detector:
        def __init__(self, cfg):
            self.trace = trajectory(repeats=2, fps=15)
            self.i = 0
            self.identity = dict(
                provider="squat-fixture",
                model_hash="fixture",
                device="cpu",
                version="1",
            )

        def detect(self, frame):
            i = min(self.i, len(self.trace.xy) - 1)
            self.i += 1
            return self.trace.xy[i : i + 1], self.trace.confidence[i : i + 1]

        def close(self):
            pass

    jobs.registry.add("pose", "squat-fixture", "1", Detector)
    cfg = jobs.snapshot()[1]
    cfg.pose = "squat-fixture"
    jobs.activate(cfg, validate=False)
    video = Path("examples/squat/two_reps.mp4").read_bytes()
    fields = META | dict(
        action_id="custom-name", exercise="squat", source="synthetic", consent=True
    )
    with TestClient(create_app(jobs=jobs, ui=False)) as client:

        def send(path, **extra):
            response = client.post(
                "/api/v1/" + path,
                files={"file": ("test.mp4", video)},
                data=dict(metadata=json.dumps(fields), **extra),
            )
            response.raise_for_status()
            job = response.json()
            for _ in range(300):
                task = client.get("/api/v1/tasks/" + job["task_id"]).json()
                if task["status"] in ("completed", "failed"):
                    assert task["status"] == "completed", task
                    return job, task
                time.sleep(0.05)
            pytest.fail("worker timed out")

        ref, task = send("references")
        assert task["quality"]["squat_count"] == 2
        assert task["review_status"] == "ready"
        ids = dict(
            reference_id=ref["reference_id"], reference_version=ref["reference_version"]
        )
        _, task = send("assessments", **ids)
        report = client.get("/api/v1/assessments/" + task["assessment_id"]).json()
        assert (
            report["score"] == 100
            and report["squat"]["count"] == 2
            and not report["export_error"]
        )
        fields["view"] = "front"
        _, task = send("assessments", **ids)
        assert (
            client.get("/api/v1/assessments/" + task["assessment_id"]).json()["score"]
            is None
        )


def test_live_routes_release_camera_and_drop_old_frames(jobs, monkeypatch):
    from sma import api

    class Capture:
        released = False

        def __init__(self, index):
            self.index = index

        def read(self):
            time.sleep(0.006)
            return True, np.zeros((240, 180, 3), np.uint8)

        def isOpened(self):
            return True

        def set(self, *args):
            return False

        def release(self):
            Capture.released = True

    class SlowModel:
        def __init__(self, cfg):
            self.identity = {"provider": "fixture"}

        def detect(self, frame):
            time.sleep(0.035)
            return np.empty((0, 19, 2)), np.empty((0, 19))

        def close(self):
            pass

    def session(cfg, template, model, lock, index, **kwargs):
        return CameraSession(cfg, template, SlowModel, lock, index, Capture, **kwargs)

    monkeypatch.setattr(api, "CameraSession", session)
    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        base = "/api/v1/live/squat"
        assert client.post(base + "?version=1").status_code == 422
        sid = client.post(base).json()["session_id"]
        assert client.post(base).status_code == 409
        url = base + "/" + sid
        first = client.get(url).json()
        assert first["image"] and first["count"] == 0 and first["phase"] is None
        seq = first["seq"]
        next_frame = client.get(url, params=dict(after=seq, shown=seq)).json()
        assert next_frame["dropped"] > 0
        assert client.post(url + "/stop").json()["stopped"]
        assert client.get(url).json()["stopped"]
    assert Capture.released


def test_evaluation_disjointness_and_missing_human_labels():
    base = Path("examples/squat")
    manifest, reports = [
        json.loads((base / name).read_text(encoding="utf8"))
        for name in ("labels.json", "reports.json")
    ]
    result = evaluate(manifest, reports)
    assert (
        result["rep_tp"] == 4
        and result["rejected_clips"] == 4
        and result["reviewer_score_mae"] is None
    )
    manifest["clips"].append(dict(id="extra", participant="synthetic", split="tune"))
    with pytest.raises(ValueError, match="参与者"):
        evaluate(manifest, reports)
