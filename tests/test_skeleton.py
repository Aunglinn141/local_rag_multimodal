import cv2
import numpy as np
from dataclasses import replace
from conftest import TestPose
from fastapi.testclient import TestClient
from test_system import META, P, submit, wait

from sma.algorithms.pose import RTMW
from sma.algorithms.features import extract
from sma.algorithms.schema import JOINTS, LEFT_EAR, LEFT_EYE, MEDIAPIPE_INDICES, NOSE, RIGHT_EAR, RIGHT_EYE
from sma.algorithms.skeleton import visual_poses
from sma.api import create_app
from sma.media import draw_head, probe, render_people
from sma.settings import defaults
from sma.verification import fixture


def test_head_landmark_layout_including_empty_frames():
    class Networks:
        def pose_model(self, frame, bboxes):
            scores = np.broadcast_to(np.arange(133), (len(bboxes), 133))
            return np.repeat(scores[:, :, None], 2, axis=2), scores

    model = RTMW.__new__(RTMW)
    model.model = Networks()
    _, scores = model._keypoints(None, [[0, 0, 10, 10]])
    assert len(set(JOINTS)) == len(set(MEDIAPIPE_INDICES)) == 29
    assert scores.tolist() == [[*range(5, 17), 17, 20, 0, 1, 2, 3, 4,
                                19, 22, 95, 116, 99, 120, 111, 132, 77, 71]]
    assert MEDIAPIPE_INDICES[19:] == [29, 30, 21, 22, 19, 20, 17, 18, 9, 10]
    xy, scores = model._keypoints(None, [])
    assert xy.shape == (0, len(JOINTS), 2) and scores.shape == (0, len(JOINTS))


def test_body_features_are_compatible_with_old_pose_traces():
    pose = fixture()
    count = len(JOINTS) - pose.xy.shape[1]
    head = np.repeat(pose.xy[:, :1], count, axis=1)
    confidence = np.pad(pose.confidence, ((0, 0), (0, count)), constant_values=0.8)
    extended = replace(pose, xy=np.concatenate((pose.xy, head), axis=1),
                       confidence=confidence, valid=confidence > 0)
    old, new = (extract(p, defaults()) for p in (pose, extended))
    np.testing.assert_allclose(new.values, old.values, equal_nan=True)
    np.testing.assert_array_equal(new.interpolated, old.interpolated)


def test_head_direction_back_view_and_short_occlusion():
    cyan, orange = (205, 242, 40, 255), (30, 151, 255, 255)
    xy = np.full((len(JOINTS), 2), np.nan, np.float32)
    xy[[0, 1, 6, 7]] = [(30, 60), (70, 60), (35, 110), (65, 110)]
    xy[[LEFT_EAR, LEFT_EYE, NOSE]] = [(50, 38), (62, 36), (70, 38)]
    def paint(points):
        layer = np.zeros((128, 100, 4), np.uint8)
        draw_head(layer, points, np.isfinite(points).all(axis=1), 3, cyan, orange)
        return layer

    # Facing right and left produces mirrored projected arrows past the nose.
    right = paint(xy)
    np.testing.assert_array_equal(right, paint(xy[:19]))
    left_xy = xy.copy()
    left_xy[:, 0] = 100 - left_xy[:, 0]
    assert right[38, 76, 3] and paint(left_xy)[38, 24, 3]
    back = xy.copy()
    back[NOSE:] = np.nan
    back_view = paint(back)
    assert np.any((back_view == orange).all(axis=2)) and not np.any((back_view == cyan).all(axis=2))
    back[[LEFT_EAR, RIGHT_EAR]] = [(42, 38), (58, 36)]
    ears_only = paint(back)
    assert np.any((ears_only == cyan).all(axis=2))
    back[[NOSE, LEFT_EYE, RIGHT_EYE]] = [(50, 35), (47, 32), (54, 32)]
    back[-2:] = [(47, 42), (53, 42)]
    np.testing.assert_array_equal(paint(back), ears_only)

    frames = np.stack([xy, xy, xy])
    frames[2, NOSE, 1] += 6
    scores = np.isfinite(frames).all(axis=2).astype(float)
    scores[1, NOSE] = 0
    trace = dict(pts=np.array([0, 100, 200]), cuts=np.array([True, False, False]),
                 starts=np.arange(4), xy=frames, scores=scores)
    points, measured = visual_poses(trace, 100, 128, 0.5, 650)[1][0]
    np.testing.assert_allclose(points[NOSE], [70, 41])
    assert not measured[NOSE] and not np.isfinite(points[RIGHT_EYE]).any()


def test_detail_overlay_ends_on_last_source_frame(work):
    import subprocess

    source, target = work / "fractional.mp4", work / "marked.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=128x128:r=30",
                    "-frames:v", "9", "-c:v", "libx264", str(source)], check=True)
    meta = probe(source)
    xy = np.full((29, 2), np.nan, np.float32)
    xy[[4, JOINTS.index("left_index_tip")]] = [[30, 60], [100, 60]]
    person = (xy, np.isfinite(xy).all(axis=1))
    render_people(source, target, meta, meta["pts_ms"][::2], [[person]] * 5, 3, lambda: None)
    assert probe(target)["pts_ms"] == meta["pts_ms"]
    cap = cv2.VideoCapture(str(target))
    try:
        ok, bgr = cap.read()
        assert ok and int(bgr[60, 65, 1]) - int(bgr[60, 65, 2]) > 80
    finally:
        cap.release()


def test_occlusion_prediction_preserves_people_time_and_cuts():
    left = fixture().xy[0]
    right = left + [200, 0]
    trace = dict(
        pts=np.array([0, 100, 200, 300, 1000, 1100, 1200]),
        starts=np.array([0, 2, 4, 4, 6, 6, 6, 8]),
        cuts=np.array([True, False, False, False, False, True, False]),
        xy=np.stack([left, right, right, left + 2, left + 6, right, left, right]),
        scores=np.ones((8, 14)),
    )
    trace["scores"][3, 4] = 0
    trace["xy"][3, 4] = [0, 0]
    people = visual_poses(trace, 600, 600, 0.5, 650)
    assert [len(p) for p in people] == [2, 2, 2, 2, 0, 0, 2]
    for i in (1, 2):
        xy, measured = min(people[i], key=lambda row: row[0][0, 0])
        np.testing.assert_allclose(xy[4], left[4] + i * 2, atol=0.01)
        assert not measured[4]
    assert not people[2][0][1].any()
    trace["cuts"][3] = True
    assert not visual_poses(trace, 600, 600, 0.5, 650)[2]
    trace["xy"][1] = left + 1
    trace["scores"][1, 8:] = 0
    assert len(visual_poses(trace, 600, 600, 0.5, 650)[0]) == 1


def test_multiplayer_reference_playback_and_admission(jobs, video, work, monkeypatch):
    detect = TestPose.detect

    def two(self, image):
        xy, conf = detect(self, image)
        xy = xy * 0.5
        return np.concatenate([xy, xy + [75, 0]]), np.repeat(conf, 2, axis=0)

    monkeypatch.setattr(TestPose, "detect", two)
    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        ref = submit(client, "/references", video, META).json()
        result = wait(client, ref["task_id"])
        assert result["review_status"] == "ready" and result["quality"]["has_skeleton"]
        assert result["quality"]["action_segment"] is None
        assert (
            client.get(f"{P}/references/{ref['reference_id']}/media?version=1").content
            == video.read_bytes()
        )
        url = f"{P}/tasks/{ref['task_id']}/skeleton"
        response = client.get(url)
        response.raise_for_status()
        path = work / "skeleton.mp4"
        path.write_bytes(response.content)
        assert probe(path)["pts_ms"] == probe(video)["pts_ms"]
        cap = cv2.VideoCapture(str(path))
        try:
            ok, bgr = cap.read()
            assert ok
            # Input is grayscale. Look for cyan bones on both subjects.
            b, g, r = cv2.split(bgr.astype(int))
            colored = (g - r > 45) & (b - r > 30)
            assert colored[:, :75].any() and colored[:, 75:].any()
        finally:
            cap.release()
        request = submit(client, "/assessments", video, META, reference_id=ref["reference_id"], reference_version=1)
        result = wait(client, request.json()["task_id"])
        assert result["status"] == "completed" and result["score_status"] == "not_scorable"
        base = f"{P}/assessments/{result['assessment_id']}"
        media = client.get(base + "/media").json()
        assert media["reference_segment"] == [0, probe(video)["duration_ms"]]
        assert client.get(media["reference"]).content == video.read_bytes()

        def unexpected_detection(*args):
            raise AssertionError("skeleton cache miss")

        monkeypatch.setattr(TestPose, "detect", unexpected_detection)
        assert (
            client.get(url, headers={"Range": "bytes=0-63"}).content
            == response.content[:64]
        )
        assert (
            client.get(url + "?playback=webm").headers["content-type"] == "video/webm"
        )
