import json
import subprocess

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_system import P, submit, wait

from sma.algorithms import alignment, features, flow, motion
from sma.algorithms.pose import SingleSubject
from sma.api import create_app
from sma.motion_evaluation import evaluate
from sma.settings import defaults
from sma.verification import fixture


def test_compensated_flow_and_missing_texture():
    rng = np.random.default_rng(21)
    image = rng.integers(0, 256, size=(180, 240), dtype=np.uint8)
    box = np.array([80, 30, 160, 155])
    translated = cv2.warpAffine(image, np.float32([[1, 0, 3], [0, 1, 1]]), (240, 180))
    descriptor, camera = flow.describe(
        image, translated, box, box + [3, 1, 3, 1], 50, 0.1
    )
    assert camera == pytest.approx(np.sqrt(10) / 5, abs=0.06)
    assert np.nanmedian(descriptor[:, 0]) < 0.03
    moved = image.copy()
    moved[30:155, 80:160] = np.roll(image[30:155, 80:160], 3, axis=1)
    descriptor, camera = flow.describe(image, moved, box, box, 50, 0.1)
    assert camera < 0.03 and np.nanmedian(descriptor[:, 0]) > 0.45
    assert np.nansum(descriptor[:, 4:]) >= 2.9
    missing, camera = flow.describe(image * 0, image * 0, box, box, 50, 0.1)
    assert np.isnan(missing).all() and np.isnan(camera)


@pytest.mark.parametrize("smooth", [features.ema, features.one_euro, features.savgol])
def test_filters_restart_at_observation_gaps(smooth):
    cfg = defaults()
    t = np.arange(22) * 67
    values = np.zeros((22, 2))
    values[9:12] = np.nan
    values[12:] = 20
    result = smooth(values, t, cfg)
    assert np.isnan(result[9:12]).all()
    assert np.allclose(result[:9], 0) and np.allclose(result[12:], 20)


def test_track_break_and_quality_gates():
    cfg = defaults()
    cfg.motion_profile = motion.VERSION
    pose = fixture()
    tracker = SingleSubject()
    for i, shift in enumerate((0, 2, 4, 200)):
        observation = tracker.select(
            (pose.xy[0] + [shift, 0])[None],
            pose.confidence[:1],
            (400, 500, 3),
            0.5,
            time_ms=i * 70,
        )
        assert observation[-1] == (3 if i == 3 else 0)
    feat = features.extract(pose, cfg)
    pack = {
        "manifest": np.array(json.dumps({"signature": "x", "profile": motion.VERSION})),
        "timestamps_ms": feat.pts_ms,
        "camera_speed": np.full(len(feat.pts_ms), 1.0),
        "flags": pose.flags.copy(),
        "pose_timestamps_ms": pose.pts_ms,
    }
    declarations = {
        "action_id": "云手",
        "view": "front",
        "side": "neutral",
        "phase_ms": [],
    }

    def compare():
        return motion.assess(
            feat, feat, pack, pack, cfg, declarations, declarations, True, {}, None
        )

    assert compare()["assessment_status"] == "INCOMPARABLE"
    pack["camera_speed"][:] = 0
    pack["flags"][4:20] = 2
    assert compare()["assessment_status"] == "INCOMPARABLE"
    pack["flags"][4:20] = 3
    assert compare()["assessment_status"] == "INSUFFICIENT_DATA"
    pose.flags[8] = 3
    grid, xy, _, _ = features.resample(pose, cfg, single_track=True)
    assert np.isnan(xy[np.abs(grid - pose.pts_ms[8]).argmin()]).all()


def test_long_alignment_preserves_checkpoint_and_run_bounds():
    cfg = defaults()
    cfg.motion_profile = motion.VERSION
    pose = fixture(frames=2000, duration_ms=133300)
    feat = features.extract(pose, cfg)
    t = feat.pts_ms[543]
    path, d = alignment.align(
        feat, feat, cfg, [t], channel_cost=lambda i, j: abs(j - i).astype(float)
    )
    assert d == 0 and np.array_equal(path[:, 0], path[:, 1])
    assert 543 in path[:, 0]


def textured_clip(work):
    rng = np.random.default_rng(17)
    background = rng.integers(20, 215, (220, 180), dtype=np.uint8)
    frames = []
    for i in range(30):
        image = background.copy()
        image[65:205, 50:127] = np.roll(
            image[65:205, 50:127], int(4 * np.sin(i / 6)), axis=1
        )
        image[:12, :12] = 6 * i
        frames.append(image)
    path = work / "textured.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            "180x220",
            "-r",
            "15",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-qp",
            "8",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=np.stack(frames).tobytes(),
        check=True,
    )
    return path


@pytest.mark.parametrize("texture", [True, False])
def test_multichannel_reference_to_report(jobs, work, video, texture):
    source = textured_clip(work) if texture else video
    meta = {
        "action_id": "云手",
        "exercise": "taichi",
        "view": "front",
        "side": "neutral",
        "source": "fixture",
        "consent": True,
        "phase_ms": [900],
        "end_ms": 1933,
    }
    with TestClient(create_app(jobs=jobs, ui=False)) as c:
        response = submit(
            c,
            "/references",
            source,
            meta | {"overrides": {"motion_profile": motion.VERSION}},
        )
        assert response.status_code == 202, response.text
        task = response.json()
        ref = wait(c, task["task_id"])
        assert ref["status"] == "completed", ref
        rid = task["reference_id"]
        pack = next((work / "app").rglob("*.motion.npz"))
        with np.load(pack, allow_pickle=False) as saved:
            assert len(saved["timestamps_ms"]) == len(saved["flow_valid"])
            assert json.loads(str(saved["manifest"]))["profile"] == motion.VERSION

        practice = work / "practice.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(source),
                "-c",
                "copy",
                "-metadata",
                "title=practice",
                str(practice),
            ],
            check=True,
        )

        def assess():
            job = submit(
                c, "/assessments", practice, meta, reference_id=rid, reference_version=1
            )
            final = wait(c, job.json()["task_id"])
            assert final["status"] == "completed", final
            return c.get(P + "/assessments/" + final["assessment_id"]).json()

        pending = assess()
        assert (
            pending["input_sha256"] != pending["reference_sha256"]
            and not pending["cache"]["motion_features"]
        )
        assert pending["score"] is None and pending["assessment_status"] == "PARTIAL", (
            pending
        )
        assert "待审核" in pending["reason"]
        assert (
            c.post(
                P + "/references/" + rid + "/publish?version=1&confirmed=true"
            ).status_code
            == 200
        )
        report = assess()
        assert report["motion"]["weights"] == motion.WEIGHTS
        assert report["cache"]["motion_alignment"]
        assert report["subscores"]["geometry"] == 100
        if texture:
            assert report["assessment_status"] == "SCORED" and report["score"] == 100, (
                report
            )
            report_file = work / "report.json"
            report_file.write_text(json.dumps(report), encoding="utf8")
            case = {
                "id": "fixture",
                "subject": "test-person",
                "split": "test",
                "report": "report.json",
                "reference": str(pack.parent.resolve()),
                "practice": str(
                    (pack.parent.parent / report["input_sha256"]).resolve()
                ),
                "reviewer_scores": [100],
                "events": [],
            }
            labels = work / "labels.json"
            labels.write_text(json.dumps([case]), encoding="utf8")
            evaluated = evaluate(labels)
            assert all(v["paired"]["mae"] == 0 for v in evaluated.values())
            # Test the offline D comparison with a controlled descriptor, independent of model inference.
            for key, sha in (
                ("practice", report["input_sha256"]),
                ("reference", report["reference_sha256"]),
            ):
                name = key + "-rgb.npz"
                np.savez(
                    work / name,
                    source_sha256=sha,
                    weights_sha256="b3b3357e" + "0" * 56,
                    torchvision_version="fixture",
                    preprocessing="fixture",
                    rgb_clip=np.ones((1, 512), np.float32),
                    clip_ms=np.array([[0, 1933]]),
                )
                case[key + "_rgb"] = name
            labels.write_text(json.dumps([case]), encoding="utf8")
            assert evaluate(labels)["D"]["paired"]["mae"] == 0
            labels.write_text(
                json.dumps([case, case | {"split": "train"}]), encoding="utf8"
            )
            with pytest.raises(ValueError, match="测试集"):
                evaluate(labels)
        else:
            assert report["assessment_status"] == "PARTIAL" and report["score"] is None
            assert report["subscores"]["flow"] is None
            assert report["motion"]["coverage"]["flow"] == 0
        mismatch = submit(
            c,
            "/assessments",
            source,
            meta | {"side": "left"},
            reference_id=rid,
            reference_version=1,
        )
        final = wait(c, mismatch.json()["task_id"])
        mismatch_report = c.get(P + "/assessments/" + final["assessment_id"]).json()
        assert (
            mismatch_report["assessment_status"] == "INCOMPARABLE"
            and mismatch_report["score"] is None
        )
