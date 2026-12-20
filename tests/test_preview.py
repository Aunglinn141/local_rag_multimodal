import subprocess

import numpy as np
from fastapi.testclient import TestClient

from sma.api import create_app
from sma.media import probe
from test_system import META, P, submit, wait
from conftest import TestPose


def test_intro_outro_on_reference_and_practice(jobs, video, work, monkeypatch):
    detect = TestPose.detect

    def detect_demo(self, image):
        if image[0, 0, 0] > 225:
            return np.empty((0, 14, 2)), np.empty((0, 14))
        return detect(self, image)

    monkeypatch.setattr(TestPose, "detect", detect_demo)
    padded = work / "credits.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", "tpad=start=18:stop=15:color=white",
         "-c:v", "libx264", "-crf", "0", str(padded)], check=True,
    )
    meta = META | {"phase_ms": [2000]}
    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        r = submit(client, "/references", padded, meta).json()
        result = wait(client, r["task_id"])
        assert result["review_status"] == "ready", result
        bounds = result["quality"]["action_segment"]
        assert bounds == [1200, 3133]
        base = f"{P}/references/{r['reference_id']}"
        preview = work / "review.mp4"
        response = client.get(base + "/media?version=1")
        response.raise_for_status()
        preview.write_bytes(response.content)
        assert abs(probe(preview)["duration_ms"] - 2000) < 70
        client.post(base + "/publish?version=1&confirmed=true").raise_for_status()

        for practice in (video, padded):
            submitted = submit(client, "/assessments", practice, META, reference_id=r["reference_id"],
                               reference_version=1).json()
            task = wait(client, submitted["task_id"])
            report = client.get(P + "/assessments/" + task["assessment_id"]).json()
            assert report["reference_segment"] == bounds
            assert report["reference_offset_ms"] == 1200
            assert report["practice_segment"] == (bounds if practice == padded else [0, 1933])
            assert report["score"] >= 98 and report["annotated_media_id"], report

        outside = submit(client, "/references", padded, META).json()
        assert wait(client, outside["task_id"])["review_status"] == "ready"
        rejected_url = f"{P}/references/{outside['reference_id']}/media"
        response = client.get(rejected_url, params={"version": 1})
        response.raise_for_status()
        preview.write_bytes(response.content)
        assert abs(probe(preview)["duration_ms"] - 2000) < 70
        manual = submit(client, "/references", padded, meta | {"start_ms": 100, "end_ms": 3900},
                        reference_id=outside["reference_id"]).json()
        checked = wait(client, manual["task_id"])
        assert checked["quality"]["action_segment"] == [100, 3900]
        assert checked["review_status"] == "ready" and checked["quality"]["scoring_reason"]
        response = client.get(rejected_url, params={"version": 2, "playback": "webm"},
                              headers={"Range": "bytes=0-127"})
        assert response.status_code == 206 and response.headers["content-type"] == "video/webm"
        assert len(response.content) == 128
        assert client.get(rejected_url, params={"version": 3}).status_code == 404
        practice = submit(client, "/assessments", padded, META, reference_id=outside["reference_id"],
                          reference_version=1).json()
        task = wait(client, practice["task_id"])
        assert task["status"] == "completed" and task["score_status"] == "not_scorable", task


def test_unlocated_reference_can_play_original(jobs, video, monkeypatch):
    monkeypatch.setattr(TestPose, "detect",
                        lambda self, frame: (np.empty((0, 14, 2)), np.empty((0, 14))))
    client = TestClient(create_app(jobs=jobs, ui=False))
    job = submit(client, "/references", video).json()
    url = f"{P}/references/{job['reference_id']}/media?version=1"
    # With no worker started, the uploaded original is immediately available.
    assert client.get(url).content == video.read_bytes()
    with client:
        result = wait(client, job["task_id"])
        assert result["review_status"] == "rejected" and result["quality"]["action_segment"] is None
        assert client.get(P + "/references").json() == []
        response = client.get(url, headers={"Range": "bytes=0-127"})
        assert response.status_code == 206 and response.content == video.read_bytes()[:128]


def test_reviewed_clip_and_codec_fallback(jobs, video, work):
    with TestClient(create_app(jobs=jobs, ui=False)) as c:
        job = submit(c, "/references", video, META | {"start_ms": 400, "end_ms": 1400}).json()
        assert wait(c, job["task_id"])["review_status"] == "ready"
        url = P + "/references/" + job["reference_id"]
        assert c.get(url + "/media?version=1").status_code == 200
        c.post(url + "/publish?version=1&confirmed=true").raise_for_status()
        for suffix, fmt in (("", "mp4"), ("&playback=webm", "webm")):
            response = c.get(url + "/media?version=1" + suffix)
            assert (
                response.status_code == 200 and response.headers["content-type"] == "video/" + fmt
            )
            clip = work / ("preview." + fmt)
            clip.write_bytes(response.content)
            info = probe(clip)
            assert info["pts_ms"][0] == 0 and 950 <= info["duration_ms"] <= 1135
        assert (
            c.get(
                url + "/media?version=1&playback=webm", headers={"Range": "bytes=0-99"}
            ).status_code
            == 206
        )
