"""Sequence recognition, contrast rescue, and independent motion evidence."""

import json
import subprocess
from dataclasses import replace
from itertools import combinations_with_replacement

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_system import P, submit, wait

from sma.algorithms import recognition as rec
from sma.algorithms import visual_motion as visual
from sma.algorithms.pose import RTMW, enhance_bright
from sma.api import create_app
from sma.verification import fixture


def test_path_matches_exhaustive_ordered_search():
    rng = np.random.default_rng(1031)
    for n, m in [(1, 1), (6, 1), (3, 4), (4, 8), (7, 5)]:
        for _ in range(10):
            t = np.cumsum(rng.integers(100, 301, n))
            ref = np.arange(m) * 200
            data = rng.integers(0, 5, (n, m)) / 4

            def objective(indices):
                value = sum(data[i, j] for i, j in enumerate(indices))
                for i in range(1, n):
                    d = indices[i] - indices[i - 1]
                    rate = (t[i] - t[i - 1]) / 200
                    value += min(0.95, 0.03 * abs(d - rate)) if d <= max(3, np.ceil(rate * 3)) else 0.95
                return value

            path = rec.ordered_path(data, t, ref)
            assert np.all(np.diff(path) >= 0)
            assert objective(path) == pytest.approx(
                min(map(objective, combinations_with_replacement(range(m), n)))
            )


def recognize(indices, duration=12000, *, names=("单鞭", "云手", "单鞭"), flags=None, flip=False):
    pose = fixture(181, 12000)
    user = replace(
        pose,
        xy=pose.xy[indices].copy(),
        valid=pose.valid[indices],
        pts_ms=np.rint(np.linspace(2000, 2000 + duration, len(indices))).astype(np.int64),
        flags=pose.flags[indices] if flags is None else flags,
    )
    user.xy *= 1.2
    user.xy += 35
    if flip:
        user.xy[:, :, 0] *= -1
    ref = rec.describe(pose, [0, 12000])
    meta = dict(action_id="24式", phase_names=names, phase_ms=[4000, 8000])
    return rec.classify(rec.describe(user, [2000, 2000 + duration]), ref, meta, [0, 12000])


@pytest.mark.parametrize("duration", [4000, 12000, 18000])
def test_ordered_recognition_with_tempo_and_original_clock(duration):
    recognition = recognize(np.arange(181), duration)
    segments = recognition["segments"]
    assert [(s["name"], s["phase"]) for s in segments] == [("单鞭", 1), ("云手", 2), ("单鞭", 3)]
    assert segments[0]["start_ms"] == 2000
    assert abs(segments[1]["start_ms"] - (2000 + duration / 3)) < 400
    assert segments[-1]["end_ms"] == 2000 + duration
    assert all(0 <= s["confidence"] <= 1 for s in segments)
    json.dumps(recognition, allow_nan=False)


def test_isolated_repeated_label_has_no_invented_position_and_skip_is_not_filled():
    (s,) = recognize(np.arange(60), 4000)["segments"]
    assert s["name"] == "单鞭" and s["phase"] is None and s["candidate_phases"] == [1, 3]
    assert s["reference_start_ms"] is None
    assert [s["phase"] for s in recognize(np.arange(60, 121), 4000)["segments"]] == [2]
    omitted = recognize(np.r_[0:60, 120:181], 8000)
    assert all(s["name"] == "单鞭" for s in omitted["segments"])
    unnamed = recognize(np.arange(181), names=[])
    assert not unnamed["labelled"] and all(s["name"] is None for s in unnamed["segments"])


def test_no_ordered_evidence_in_static_mirrored_reversed_or_missing_frames():
    assert recognize(np.zeros(181, dtype=int)) is None
    assert recognize(np.arange(181)[::-1]) is None
    assert recognize(np.arange(181), flip=True) is None
    assert recognize(np.arange(181), flags=np.full(181, 2)) is None
    flags = np.zeros(181)
    flags[50:130] = 1
    result = recognize(np.arange(181), flags=flags)
    assert all(s["end_ms"] < 5400 or s["start_ms"] > 10500 for s in result["segments"])


def test_contrast_retries_empty_and_weak_detections_without_mixing_people():
    pale = np.full((120, 160, 3), 238, np.uint8)
    pale[10:110, 55:105] = 215
    original = pale.copy()
    assert enhance_bright(np.full_like(pale, 255)) is None
    assert enhance_bright(pale - 150) is None
    assert enhance_bright(pale).std() > pale.std()

    class Network:
        count = 0

        def det_model(self, frame):
            n = self.count if frame.std() < 18 else 1
            return np.tile([50, 5, 110, 115], (n, 1))

        def pose_model(self, frame, bboxes):
            return np.full((len(bboxes), 133, 2), 55), np.full(
                (len(bboxes), 133), 0.9 if frame.std() > 18 else 0.1
            )

    model = RTMW.__new__(RTMW)
    model.model = Network()
    for n in (0, 1, 2):
        model.model.count = n
        out = model.detect(pale, include_boxes=True)
        assert len(out[0]) == len(out[2]) == max(1, n)
        assert out[1].min() == (0.9 if n < 2 else 0.1)
        seq = list(model.detect_sequence(iter(enumerate([pale, pale])), include_boxes=True))
        assert all(len(s[2][0]) == max(1, n) for s in seq)
    np.testing.assert_array_equal(pale, original)


def motion_clip(direction=1, shade=90):
    images = []
    for i in range(15):
        frame = np.full((120, 160), 240, np.uint8)
        x = 72 + i * 4 * direction
        cv2.rectangle(frame, (x, 40), (x + 20, 80), shade, -1)
        images.append(frame)
    return dict(
        times=np.arange(200, 3000, 200),
        motion=np.array([visual.descriptor(a, b, 200) for a, b in zip(images, images[1:])]),
    )


def test_independent_motion_rejects_static_opposite_and_camera_pan():
    ref = motion_clip()
    result = visual.compare(motion_clip(shade=225), ref)
    assert result["score"] > 90 and result["coverage"] > 0.9
    assert visual.compare(motion_clip(0), ref)["score"] is None
    assert visual.compare(motion_clip(-1), ref)["score"] is None
    frame = np.random.default_rng(122).integers(0, 255, (120, 160), np.uint8)
    assert visual.descriptor(frame, np.roll(frame, 3, axis=1), 200) is None


def test_isolated_bystander_is_masked_but_sustained_ambiguity_blocks_visual_score():
    video = motion_clip()
    pose = fixture(61, 3000)
    pose.flags[2] = 2
    result = visual.compare(video, video, pose)
    assert result["score"] is not None and result["coverage"] < 1
    assert np.isfinite(video["motion"]).all()
    pose.flags[3:40] = 2
    assert visual.compare(video, video, pose)["score"] is None
    pose.flags[:] = 0
    pose.flags[25] = 3
    assert visual.compare(video, video, pose)["score"] is None


META = dict(
    action_id="24式",
    exercise="taichi",
    view="front",
    side="neutral",
    phase_ms=[900],
    phase_names=["起势", "云手"],
    source="fixture",
)


def test_automatic_video_endpoint_pins_named_reference_and_skips_duplicate(jobs, video):
    with TestClient(create_app(jobs=jobs, ui=False)) as client:

        def auto(**data):
            return client.post(
                P + "/taichi/recognize", files={"file": ("clip.mp4", video.read_bytes())}, data=data
            )

        assert auto().status_code == 422
        first = submit(client, "/references", video, META | {"phase_names": []}).json()
        wait(client, first["task_id"])
        second = submit(client, "/references", video, META, reference_id=first["reference_id"]).json()
        wait(client, second["task_id"])
        assert auto(consent=False).status_code == 422
        task = wait(client, auto().raise_for_status().json()["task_id"])
        assert task["status"] == "completed" and task["score_ready"], task
        result = client.get(P + "/assessments/" + task["assessment_id"]).json()
        assert result["reference_version"] == 2 and result["reference_selection"] == "automatic"
        assert [s["name"] for s in result["recognition"]["segments"]] == ["起势", "云手"]
        assert result["taichi"]["phases"][1]["checks"][0]["id"] == "cloud_hands"
        assert result["score_status"] == "scored"
        assert "visual_motion" not in result
        assert result["cache"]["pose"]
        payload = json.loads(jobs.task(task["task_id"])["payload"])
        assert payload["version"] == 2 and "candidates" not in payload
        assert auto(start_ms=8000).status_code == 422


def test_weak_video_produces_separate_visual_result_or_explicit_no_match(jobs, work, monkeypatch):
    def clip(name, shade, *, moving=True):
        path = work / (name + ".mp4")
        images = []
        for i in range(30):
            b = np.full((220, 180, 3), 240, np.uint8)
            # Corner intensity drives the deterministic test pose network.
            b[:8, :8] = i * 6
            x = 35 + (i * 3 if moving else 0)
            b[52:142, x : x + 22] = shade
            images.append(b)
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
            input=np.asarray(images).tobytes(),
            check=True,
        )
        return path

    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        ref = submit(client, "/references", clip("reference", 80), META).json()
        assert wait(client, ref["task_id"])["review_status"] == "ready"
        model = jobs.pipeline.model
        monkeypatch.setattr(model, "detect", lambda frame: (np.empty((0, 14, 2)), np.empty((0, 14))))
        practice = clip("pale", 221)
        for request in (
            submit(client, "/taichi/recognize", practice),
            submit(
                client,
                "/assessments",
                practice,
                META | dict(phase_names=[], phase_ms=[]),
                reference_id=ref["reference_id"],
                reference_version=1,
            ),
        ):
            task = wait(client, request.raise_for_status().json()["task_id"])
            assert task.get("assessment_id"), task
            report = client.get(
                P + "/assessments/" + task["assessment_id"] + "?include_demonstration=true"
            ).json()
            assert report["score"] is None and report["score_status"] == "not_scorable"
            assert not report["events"] and not report["frame_pairs"]
            assert report["visual_motion"]["score"] > 80
            assert not report.get("recognition", {}).get("segments")
        still = clip("still", 221, moving=False)
        task = wait(client, submit(client, "/taichi/recognize", still).json()["task_id"])
        assert task["score_status"] == "no_match" and task["reason"] and "assessment_id" not in task
