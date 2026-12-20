import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sma.algorithms import alignment, features, taichi, taichi_forms
from sma.media import probe
from sma.algorithms.catalog import catalog
from sma.algorithms.schema import GROUPS
from sma.api import create_app
from sma.settings import defaults
from sma.services.pipeline import comparison
from sma.verification import fixture


META = dict(action_id="云手", view="front", side="neutral")


def replay(
    indices, duration, *, form="云手", degrees=0, hidden=False, names=None, action=None, target_phase=None
):
    cfg = defaults()
    original = fixture(frames=181, duration_ms=12000)
    ref = features.extract(original, cfg)
    marks = [4000, 8000]
    template = taichi.build(ref, marks, cfg, original)
    n = len(indices)
    pts = np.rint(np.linspace(0, duration, n)).astype(np.int64)
    u = replace(
        original,
        xy=original.xy[indices].copy(),
        confidence=original.confidence[indices].copy(),
        valid=original.valid[indices].copy(),
        flags=original.flags[indices].copy(),
        frame_index=np.arange(n),
        pts_ms=pts,
    )
    angle = np.minimum(
        np.clip((pts - 4800) / 200, 0, 1), np.clip((7200 - pts) / 200, 0, 1)
    ) * np.deg2rad(degrees)
    x, y = (u.xy[:, 4] - u.xy[:, 2]).T
    u.xy[:, 4] = u.xy[:, 2] + np.stack(
        (np.cos(angle) * x - np.sin(angle) * y, np.sin(angle) * x + np.cos(angle) * y),
        axis=-1,
    )
    if hidden:
        mask = (pts >= 3800) & (pts <= 8200)
        u.valid[mask, 4] = False
        u.confidence[mask, 4] = 0
    user = features.extract(u, cfg)
    refmeta = dict(META, action_id=form, phase_ms=marks, phase_names=names or [])
    meta = dict(META, action_id=action or form)
    base = comparison(user, ref, cfg, meta, refmeta, marks, alignment.align, catalog())
    return taichi.assess(user, u, template, cfg, meta, refmeta, ref, base, target_phase=target_phase)


@pytest.mark.parametrize(
    ("indices", "duration", "expected"),
    [
        (np.arange(0, 181, 3), 4000, [1, 2, 3]),
        (np.arange(181), 18000, [1, 2, 3]),
        (np.arange(60, 121), 4000, [2]),
        (np.arange(121), 8000, [1, 2]),
        (np.arange(60, 181), 8000, [2, 3]),
        (np.r_[0:60, 120:181], 8000, [1, 3]),
    ],
)
def test_real_reference_coverage_gates_whole_score(indices, duration, expected):
    report = replay(indices, duration)
    info = report["taichi"]
    assert [p["index"] for p in info["phases"] if p["score"] is not None] == expected
    if expected == [1, 2, 3]:
        assert (
            report["score_status"] == "scored"
            and report["score"] > 95
            and info["complete"]
        )
    else:
        assert (
            report["score_status"] == "partial"
            and report["score"] is None
            and not info["complete"]
        )
        assert (
            info["reference_coverage"] < 0.81 and info["whole_skeleton_score"] is None
        )
        if expected == [2]:
            assert (
                0.28 < info["reference_coverage"] < 0.4
                and info["matched_coverage"] > 0.95
            )


@pytest.mark.parametrize("form", ["手挥琵琶", "云手"])
def test_form_checks_localise_forearm_error_and_keep_occlusion_unscored(form):
    reports = [replay(np.arange(181), 12000, form=form, degrees=d) for d in (0, 30, 90)]
    phases = [r["taichi"]["phases"][1] for r in reports]
    hands = [p["checks"][0] for p in phases]
    assert (
        hands[0]["score"] > 98
        and hands[0]["score"] > hands[1]["score"] > hands[2]["score"]
    )
    assert hands[2]["score"] < phases[2]["checks"][1]["score"]
    assert (
        phases[2]["score"] < phases[0]["score"] and phases[2]["form_score"] is not None
    )
    start, end = hands[2]["review_interval_ms"]
    assert 4700 <= start < end <= 7300
    assert any(
        e["phase_id"] == 2 and e["start_ms"] < 7200 and e["end_ms"] > 4800
        for e in reports[2]["events"]
    )
    if form == "手挥琵琶":
        assert any(
            e["rule_id"] == hands[2]["id"] and e["body_part"] == "left_elbow"
            for e in reports[2]["events"]
        )
    hidden = replay(np.arange(181), 12000, form=form, hidden=True)
    middle = hidden["taichi"]["phases"][1]
    assert hidden["score"] is None
    assert (
        middle["checks"][0]["status"] == "insufficient_visibility"
        and middle["checks"][0]["score"] is None
    )
    assert middle["checks"][1]["score"] is not None


def test_named_form_inside_routine_is_only_scored_in_its_reference_interval():
    out = replay(
        np.arange(60, 121),
        4000,
        form="24式",
        names=["起势", "手挥琵琶", "云手"],
        action="手挥琵琶",
    )
    assert out["score_status"] == "partial" and out["score"] is None
    a, b, c = out["taichi"]["phases"]
    assert a["score"] is None and c["score"] is None
    assert (
        b["name"] == "手挥琵琶"
        and b["score"] > 90
        and b["checks"][0]["id"] == "pipa_hands"
    )

    # Pin the exact occurrence for a repeat, even when the routine uses the same title twice.
    repeat = replay(np.arange(120, 181), 4000, form="24式", names=["单鞭", "云手", "单鞭"],
                    action="单鞭", target_phase=3)
    assert [p["index"] for p in repeat["taichi"]["phases"] if p["score"] is not None] == [3]
    unnamed = replay(np.arange(181), 12000, form="24式", target_phase=2)
    assert [p["index"] for p in unnamed["taichi"]["phases"] if p["score"] is not None] == [2]


@pytest.mark.parametrize(
    ("form", "hand"), [("手挥琵琶", "hand_gap"), ("云手", "wrist_dy")]
)
def test_timing_checks_relative_order_visibility_and_global_tempo(form, hand):
    t = np.arange(0, 4001, 100)

    def ramp(start):
        v = np.clip((t - start) / 700, 0, 1)
        return 1 - v if hand == "hand_gap" else v - 0.5

    ref = {"stance": np.clip((t - 900) / 800, 0, 1), hand: ramp(2100)}
    rows = np.arange(len(t))

    def check(user, visible):
        return taichi_forms.coordination(
            form, user, ref, rows, rows, visible, 2 * t, t, True, defaults()
        )

    good = np.ones(len(t), bool)
    assert check(ref, good)["score"] == 100
    assert check(ref | {hand: ramp(200)}, good)["score"] < 50
    still = ref | {hand: np.ones(len(t))}
    assert (
        check(still, good)["status"] == "missing_transition"
        and check(still, good)["score"] == 0
    )
    good[20:28] = False
    assert check(still, good)["score"] is None


def sample():
    cfg = defaults()
    pose = fixture(frames=190, duration_ms=12000)
    reference = features.extract(pose, cfg)
    return cfg, pose, reference, taichi.build(reference, [4000, 8000], cfg, pose)


def test_full_fusion_and_local_tracking_gap():
    cfg, pose, ref, template = sample()
    baseline = dict(score=94.0, subscores={g: 94.0 for g in GROUPS})
    report = taichi.assess(ref, pose, template, cfg, META, META, ref, baseline)
    info = report["taichi"]
    assert report["score_status"] == "scored"
    assert report["score"] == round(
        0.7 * baseline["score"] + 0.3 * info["whole_phase_score"], 1
    )
    assert len(info["phases"]) == 3 and info["phase_source"] == "marked"
    pose.flags[91:106] = 1
    pose.valid[91:106] = False
    user = features.extract(pose, cfg)
    report = taichi.assess(user, pose, template, cfg, META, META, ref, {"score": None})
    info = report["taichi"]
    assert report["score_status"] == "partial" and report["score"] is None
    parts = info["assessed_segments"]
    assert parts["score"] == round(
        0.7 * parts["skeleton_score"] + 0.3 * parts["phase_score"], 1
    )
    (gap,) = info["interruptions"]
    assert gap["flag"] == 1 and gap["start_ms"] == pose.pts_ms[91]
    assert all(
        e["end_ms"] < gap["start_ms"] or e["start_ms"] > gap["end_ms"]
        for e in report["events"]
    )


def test_no_score_for_static_mismatched_or_opposite_facing():
    for case in ("still", "declaration", "back"):
        cfg, p, ref, template = sample()
        meta = META
        if case == "still":
            p.xy[:] = p.xy[0]
        elif case == "back":
            p.xy[:, :, 0] *= -1
        else:
            meta = META | {"view": "back"}
        report = taichi.assess(
            features.extract(p, cfg), p, template, cfg, meta, META, ref, {}
        )
        assert report["score"] is None and report["taichi"]["assessed_segments"] is None
        assert not report["events"]


def test_live_sequence_and_lost_frame():
    cfg, p, _, template = sample()
    live = taichi.Follower(template, cfg)
    phases = []
    for i, t in enumerate(p.pts_ms):
        result = live.update(
            int(t), p.xy[i], p.valid[i], p.confidence[i], int(p.flags[i])
        )
        if result["phase_index"] is not None:
            phases.append(result["phase_index"])
    assert sorted(set(phases)) == [1, 2, 3] and phases == sorted(phases)
    lost = live.update(int(t) + 80, p.xy[-1], p.valid[-1], p.confidence[-1], 3)
    assert lost["frame_score"] is None and "位置跳变" in lost["cue"]


def test_uploaded_taichi_uses_both_scorers(jobs, video, monkeypatch):
    from sma import api
    from sma.services.live import CameraSession
    from sma.squat_benchmark import Replay

    def replay_session(*args, **kwargs):
        return CameraSession(*args, **kwargs, capture=lambda _: Replay(Path(video), 0))

    monkeypatch.setattr(api, "CameraSession", replay_session)
    meta = META | dict(source="fixture", consent=True, exercise="taichi")
    prefix = "/api/v1"
    with TestClient(create_app(jobs=jobs, ui=False)) as client:

        def submit(path, **args):
            res = client.post(
                prefix + path,
                files={"file": ("pose.mp4", video.read_bytes())},
                data=dict(metadata=json.dumps(meta), **args),
            )
            res.raise_for_status()
            body = res.json()
            for _ in range(250):
                task = client.get(prefix + "/tasks/" + body["task_id"]).json()
                if task["status"] in ("completed", "failed"):
                    assert task["status"] == "completed", task
                    return body, task
                time.sleep(0.05)
            pytest.fail("worker timed out")

        ref, r = submit("/references")
        assert r["quality"]["taichi_phases"] == 1
        _, t = submit(
            "/assessments",
            reference_id=ref["reference_id"],
            reference_version=ref["reference_version"],
        )
        out = client.get(prefix + "/assessments/" + t["assessment_id"]).json()
        assert (
            out["score_status"] == "scored"
            and out["taichi"]["whole_skeleton_score"] == 100
        )
        assert client.get(prefix + "/references").json()[0]["taichi"]
        assert out["taichi"]["whole_phase_score"] > 90 and out["export_error"] is None
        # An old report retains its original export and gets an atomic v2 sidecar.
        record = jobs.store.one(
            "SELECT * FROM assessment WHERE id=?", (t["assessment_id"],)
        )
        folder = jobs.store.output(record["owner"], record["id"])
        original = folder / "report.json"
        legacy = json.loads(original.read_text(encoding="utf8"))
        legacy["taichi"]["version"] = legacy["provider_versions"]["taichi"] = (
            "taichi-skeleton-phase-1"
        )
        legacy["score"] = 7.0
        original.write_text(json.dumps(legacy), encoding="utf8")
        revised = client.get(prefix + "/assessments/" + t["assessment_id"]).json()
        assert (
            revised["taichi"]["version"] == taichi.VERSION
            and revised["score"] == out["score"]
        )
        assert json.loads(original.read_text(encoding="utf8"))["score"] == 7.0
        assert jobs.pipeline.historical_report_path(record) != original
        live = client.post(
            prefix + "/live/taichi",
            params=dict(reference_id=ref["reference_id"], version=1),
        )
        live.raise_for_status()
        url = prefix + "/live/taichi/" + live.json()["session_id"]
        seq = 0
        for _ in range(25):
            frame = client.get(url, params=dict(after=seq)).json()
            if frame.get("waiting"):
                continue
            assert frame["mode"] == "taichi" and "count" not in frame
            seq = frame["seq"]
            if frame["frame_score"] is not None:
                break
        assert frame["phase_index"] == 1 and frame["reference_ms"] is not None
        assert client.post(url + "/stop").json()["stopped"]


def test_reference_upload_accepts_named_stages_and_multichannel_cannot_promote_a_fragment(
    jobs, video
):
    from test_system import submit, wait

    prefix = "/api/v1"
    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        meta = META | dict(
            exercise="taichi",
            source="fixture",
            consent=True,
            action_id="24式",
            phase_ms=[900],
            phase_names=["起势", "云手"],
            start_ms=200,
            end_ms=1933,
            overrides={"motion_profile": "multichannel_v1"},
        )
        invalid = submit(client, "/references", video, meta | {"phase_names": ["云手"]})
        assert invalid.status_code == 422
        fields = {k: v for k, v in meta.items() if k != "overrides"}
        response = client.post(
            prefix + "/references/upload",
            files={"file": ("named.mp4", video.read_bytes())},
            data=fields | {"motion_profile": "multichannel_v1"},
        )
        response.raise_for_status()
        ref = response.json()
        assert wait(client, ref["task_id"])["status"] == "completed"
        client.post(
            prefix
            + "/references/"
            + ref["reference_id"]
            + "/publish?version=1&confirmed=true"
        ).raise_for_status()
        practice = META | dict(
            exercise="taichi", source="fixture", consent=True, start_ms=900, end_ms=1933
        )
        task = submit(
            client,
            "/assessments",
            video,
            practice,
            reference_id=ref["reference_id"],
            reference_version=1,
        ).json()
        result = wait(client, task["task_id"])
        assert result["status"] == "completed", result
        report = client.get(prefix + "/assessments/" + result["assessment_id"]).json()
        assert report["score"] is None and report["assessment_status"] == "PARTIAL"
        info = report["motion"]
        assert info["taichi_phases"][0]["score"] is None
        assert (
            info["taichi_phases"][1]["name"] == "云手"
            and info["skeleton_segments"]["score"] is not None
        )
        path = prefix + "/assessments/" + result["assessment_id"]
        demo = client.get(path, params={"include_demonstration": True}).json()[
            "demonstration"
        ]
        assert demo["action"] == "云手" and demo["phase"] == 2 and demo["focus"]
        start, end = demo["reference_interval_ms"]
        assert (
            report["reference_segment"][0] >= 200
            and start == 900
            and 1800 <= end <= 1933
        )
        assert client.get(path + "/reference", params={"phase": 1}).status_code == 404
        clip = client.get(path + "/reference", params={"phase": 2})
        clip.raise_for_status()
        saved = video.with_name("demonstration.mp4")
        saved.write_bytes(clip.content)
        assert abs(probe(saved)["duration_ms"] - (end - start)) < 150
        capture = cv2.VideoCapture(str(saved))
        try:
            success, first_frame = capture.read()
            # The source fixture gets brighter by six levels per frame at 15 FPS.
            assert success and abs(float(first_frame.mean()) - 6 * 14) < 6
        finally:
            capture.release()
        assert (
            client.get(
                path + "/reference?phase=2", headers={"Range": "bytes=0-31"}
            ).status_code
            == 206
        )
        webm = client.get(path + "/reference", params={"phase": 2, "playback": "webm"})
        assert webm.status_code == 200 and webm.headers["content-type"] == "video/webm"
        assert webm.content.startswith(bytes.fromhex("1a45dfa3"))
        newer = submit(
            client,
            "/references",
            video,
            meta | {"phase_names": ["起势", "单鞭"]},
            reference_id=ref["reference_id"],
        ).json()
        assert (
            wait(client, newer["task_id"])["status"] == "completed"
            and newer["reference_version"] == 2
        )
        assert (
            client.get(path, params={"include_demonstration": True}).json()[
                "demonstration"
            ]
            == demo
        )
        record = jobs.store.one(
            "SELECT * FROM assessment WHERE id=?", (result["assessment_id"],)
        )
        original = jobs.store.output(record["owner"], record["id"]) / "report.json"
        legacy = json.loads(original.read_text(encoding="utf8"))
        legacy["provider_versions"]["taichi"] = "taichi-skeleton-phase-1"
        legacy.update(score_status="scored", assessment_status="VALID", score=95.0)
        original.write_text(json.dumps(legacy), encoding="utf8")
        revised = client.get(prefix + "/assessments/" + result["assessment_id"]).json()
        assert revised["score"] is None and revised["assessment_status"] == "PARTIAL"
        assert revised["provider_versions"]["taichi"] == taichi.VERSION
        assert revised["motion"]["taichi_phases"] == info["taichi_phases"]
        assert json.loads(original.read_text(encoding="utf8"))["score"] == 95


def test_practice_demo_follows_lowest_measured_phase_and_keeps_reference_time():
    from sma.api import practice_demonstration

    phases = [
        dict(
            index=1,
            score=None,
            name="起势",
            reference_start_ms=0,
            reference_end_ms=9000,
        ),
        dict(
            index=2,
            score=0,
            name="手挥琵琶",
            reference_start_ms=9000,
            reference_end_ms=14000,
            checks=[dict(score=None, label="未测"), dict(score=35, label="合手位置")],
        ),
        dict(index=3, score=90, reference_start_ms=14000, reference_end_ms=25000),
    ]
    report = dict(
        score_status="partial",
        reference_segment=[8000, 20000],
        taichi={"phases": phases},
    )
    assert practice_demonstration(report, "24式") == dict(
        action="手挥琵琶",
        phase=2,
        reference_interval_ms=[9000, 14000],
        focus="合手位置",
    )
    assert practice_demonstration(report, "24式", 3)["reference_interval_ms"] == [
        14000,
        20000,
    ]
    report["score_status"] = "not_scorable"
    assert practice_demonstration(report, "24式") == dict(
        action="24式", phase=None, reference_interval_ms=[8000, 20000], focus=None
    )
    report.pop("reference_segment")
    assert practice_demonstration(report, "24式")["reference_interval_ms"] is None


def test_paired_practice_uses_sustained_matched_evidence_and_pins_the_repeat():
    from sma.practice import compare_repeat, practice_demonstration

    base = dict(name="云手", complete=False, matched_frames=21, reference_start_ms=10000,
                reference_end_ms=20000, intervals_ms=[[2000, 5000]])
    stages = [dict(base, index=1, score=10, reference_coverage=.04),
              dict(base, index=2, score=50, reference_coverage=.55, reference_start_ms=20000, reference_end_ms=30000)]
    event = dict(phase_id=2, start_ms=2100, end_ms=3300, key_ms=3000, reference_key_ms=23000,
                 confidence=.8, body_part="right_elbow", metric="right_elbow", rule_id="right_elbow/threshold",
                 observed=45, reference=60, feedback="右肘开合")
    report = dict(score_status="partial", reference_segment=[10000, 30000], practice_segment=[0, 6000],
                  taichi={"phases": stages}, events=[event], config_version="c", provider_versions={"scoring": "v"})
    first = practice_demonstration(report, "整套")
    assert first["phase"] == 2 and first["name_verified"]
    assert first["anchor_ms"] == 3000 - first["practice_interval_ms"][0] == 23000 - first["reference_interval_ms"][0]
    report["repeat_target"] = first | dict(assessment_id="a", config_version="c", scoring_version="v")
    report["events"] = [event | {"start_ms": 2700}]
    second = practice_demonstration(report, "整套")
    delta = compare_repeat(report, second)
    assert (delta["measure"], delta["previous"], delta["current"]) == ("event_ms", 1200, 600)
    stages[1]["reference_coverage"] = None
    for changed in ({"confidence": .1}, {"confidence": None}, {"end_ms": None}, {"reference_key_ms": 29123},
                    {"observed": 90}, {"observed": None}, {"key_ms": 5100}):
        report["events"] = [event | changed]
        missing = practice_demonstration(report, "整套")
        assert missing["reference_only"] and "practice_interval_ms" not in missing
        assert not compare_repeat(report, missing)["comparable"]
    report.pop("repeat_target")
    report["events"] = [event]
    assert practice_demonstration(report, "整套")["event"]["key_ms"] == 3000


def test_subtitle_chapters_only_apply_to_the_matching_media_and_preserve_manual_names():
    from sma.algorithms.taichi_chapters import apply_titles, VIDEO_SHA256

    meta = dict(action_id="24式完整版", phase_ms=[], start_ms=83350, end_ms=202702)
    unknown = meta.copy()
    apply_titles("other", unknown)
    assert "phase_names" not in unknown
    apply_titles(VIDEO_SHA256, meta)
    assert meta["phase_names"][0] == "手挥琵琶" and meta["phase_names"][-1] == "云手"
    assert meta["phase_ms"][0] == 93093 and meta["phase_ms"][-1] == 183717
    manual = meta | {"phase_ms": [], "phase_names": ["教练命名"]}
    apply_titles(VIDEO_SHA256, manual)
    assert manual["phase_names"] == ["教练命名"]


def test_review_annotates_real_source_joints_on_independent_clocks_and_rejects_occlusion():
    from sma.services.frame_review import frame_pairs, joint_measurement
    from sma.services.reference_match import ordered_similarity

    practice = fixture()
    ref = replace(practice, pts_ms=practice.pts_ms + 8000, frame_index=practice.frame_index + 120)
    at = 7
    assert joint_measurement(practice, 17, [0, 2, 4]) is None
    event = dict(phase_id=1, confidence=.95, body_part="left_elbow", metric="left_elbow",
                 start_ms=0, end_ms=3000, frame=at, reference_frame=at+120,
                 key_ms=int(practice.pts_ms[at]), reference_key_ms=int(ref.pts_ms[at]), reference=3)
    phase = dict(index=1, score=90, name="云手", reference_start_ms=8000, reference_end_ms=11000,
                 intervals_ms=[[0, 3000]])
    report = {"events": [event], "taichi": {"phases": [phase]}}
    pair, = frame_pairs(report, {"phase": 1}, practice, ref)
    assert pair["joint"] == "left_elbow" and pair["reference"]["time_ms"] == pair["practice"]["time_ms"] + 8000
    expected = features.angle(*(ref.xy[at:at+1, j] for j in (0, 2, 4)))[0]
    assert pair["reference"]["angle_deg"] == round(expected, 1) != event["reference"]
    assert pair["practice"]["angle_deg"] == pair["reference"]["angle_deg"]
    mirrored = replace(ref, xy=ref.xy * np.array([-1, 1]))
    assert ordered_similarity(practice, ref) > 0 and ordered_similarity(practice, mirrored) == 0
    assert not frame_pairs(report, {"phase": 1}, practice, mirrored)
    covered = replace(practice, flags=np.full_like(practice.flags, 2))
    assert not frame_pairs(report, {"phase": 1}, covered, ref)
