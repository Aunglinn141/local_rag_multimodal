import numpy as np
import pytest
from pydantic import ValidationError

from sma.algorithms.catalog import catalog
from sma.algorithms.features import extract, angle
from sma.algorithms.alignment import align
from sma.algorithms.pose import RTMW, SingleSubject
from sma.algorithms.segments import action_slice
from sma.algorithms.schema import Uncomparable
from sma.algorithms.scoring import total
from sma.services.pipeline import comparison
from sma.settings import defaults, Settings
from sma.verification import fixture, golden


CFG = defaults()
REG = catalog()
META = dict(action_id="demo", view="front", side="left")


def test_gpu_pipeline_keeps_frame_and_detection_order():
    class Networks:
        def det_model(self, frame):
            n = int(frame[0, 0, 0]) % 3
            return np.full((n, 4), frame[0, 0, 0])

        def pose_model(self, frame, bboxes):
            value = frame[0, 0, 0]
            assert np.all(bboxes == value)
            return np.full((len(bboxes), 133, 2), value), np.ones((len(bboxes), 133))

    model = RTMW.__new__(RTMW)
    model.model = Networks()
    inputs = [np.full((16, 16, 3), i, dtype=np.uint8) for i in range(7)]
    results = list(model.detect_sequence(iter(enumerate(inputs))))
    assert [i for i, _, _ in results] == list(range(len(inputs)))
    for i, shape, (xy, confidence) in results:
        assert shape == inputs[i].shape
        expected_xy, expected_confidence = model.detect(inputs[i])
        np.testing.assert_array_equal(xy, expected_xy)
        np.testing.assert_array_equal(confidence, expected_confidence)
    detailed = model.detect_sequence(iter(enumerate(inputs)), include_boxes=True)
    for i, _, (xy, confidence, boxes) in detailed:
        np.testing.assert_array_equal(boxes, model.model.det_model(inputs[i]))
        assert len(xy) == len(confidence) == len(boxes)


def assess(u, r, phases=(), decl=META):
    return comparison(extract(u, CFG), extract(r, CFG), CFG, decl, META, phases, align, REG)


def test_self_round_and_angles():
    golden(CFG, REG)
    assert (
        total(dict(upper=86, lower=78, torso=92, trajectory=83, smoothness=85), CFG.weights) == 84.1
    )
    a = np.array([[0.0, 1.0], [0.0, 0.0]])
    result = angle(a, np.zeros((2, 2)), np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert result[0] == 90 and np.isnan(result[1])


def test_translation_scale_and_speed():
    r = fixture()
    u = fixture()
    u.xy = u.xy * 1.4 + [123, 46]
    assert assess(u, r)["score"] == 100
    slower = assess(fixture(frames=60, duration_ms=4000), r)
    assert slower["score_status"] == "scored"
    assert min(slower["subscores"][g] for g in ("upper", "lower", "torso", "trajectory")) >= 95


def test_evidence_and_partial():
    u = fixture()
    u.xy[8:32, 5, 1] -= 32
    result = assess(u, fixture())
    assert result["subscores"]["upper"] < 95
    assert any(
        e["body_part"] == "right_elbow" and e["frame"] >= 0 and e["reference_frame"] >= 0
        for e in result["events"]
    )
    u = fixture()
    u.valid[:, 4] = False
    result = assess(u, fixture())
    assert result["score_status"] == "partial" and result["score"] is None
    assert result["subscores"]["upper"] is None


def test_reject_view_mirror_occlusion_and_identity():
    u = fixture()
    assert assess(u, u, decl=META | {"view": "side"})["score"] is None
    r = fixture()
    u.xy[:, :, 0] *= -1
    assert assess(u, r)["score_status"] == "not_scorable"
    u = fixture()
    u.valid[7:32, 2:6] = False
    u.valid[7:32, 8:12] = False
    assert assess(u, r)["score"] is None
    u = fixture()
    u.flags[17] = 3
    assert assess(u, r)["score"] is None
    t = SingleSubject()
    assert t.select(np.zeros((2, 14, 2)), np.ones((2, 14)), (200, 200), 0.5)[-1] == 2


def test_stage_omission_and_step_bounds():
    r = fixture(frames=60)
    r.xy[21:38, 2:6] += 145
    out = assess(fixture(frames=60), r, [1450])
    assert out["score"] is None
    x, y = extract(fixture(frames=55, duration_ms=3600), CFG), extract(fixture(), CFG)
    path, _ = align(x, y, CFG)
    assert tuple(path[0]) == (0, 0) and tuple(path[-1]) == (len(x.pts_ms) - 1, len(y.pts_ms) - 1)
    for axis in range(2):
        runs = np.flatnonzero(np.diff(np.r_[False, np.diff(path[:, axis]) == 0, False])).reshape(
            -1, 2
        )
        assert all(b - a <= CFG.max_run for a, b in runs)


def test_invalid_profile_and_provider():
    d = CFG.model_dump()
    d["alignment_scales"]["left_elbow"]["unit"] = "ratio"
    with pytest.raises(ValidationError):
        Settings.model_validate(d)
    invalid = CFG.model_copy(update={"pose": "unregistered"})
    with pytest.raises(ValueError):
        REG.versions(invalid)


def test_auto_segment_preserves_holds_and_internal_tracking_errors():
    # Three seconds of standing at each end, with a pause and occlusion during the action.
    p = fixture(frames=180, duration_ms=11933)
    p.xy[:45] = p.xy[45]
    p.xy[-45:] = p.xy[-46]
    p.xy[82:92] = p.xy[82]
    p.flags[96:108] = 1
    p.valid[96:108] = False
    region = action_slice(p)
    assert 0 < region.start < 45 < 108 < 135 < region.stop < len(p.pts_ms)
    assert 1 in p.flags[region]

    # A stationary full-body posture alone has no evidence of an intro or outro.
    p.xy[:] = p.xy[45]
    assert action_slice(p) == slice(0, len(p.pts_ms))
    p.valid[:] = False
    with pytest.raises(Uncomparable):
        action_slice(p)


def test_auto_segment_skips_stationary_presenter_across_a_cut():
    p = fixture(frames=150, duration_ms=9933)
    p.xy[:45] = p.xy[0] + [80, 0]
    p.flags[45] = 3
    p.valid[45] = False
    p.flags[85] = 3
    p.valid[85] = False
    p.xy[-35:] = p.xy[-1]
    p.valid[112:115] = False
    p.flags[112:115] = 1
    region = action_slice(p)
    assert region.start == 46 and region.stop == 112
    assert 3 in p.flags[region]  # An identity switch inside the action still disqualifies it.
