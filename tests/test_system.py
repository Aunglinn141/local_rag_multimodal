import json
from pathlib import Path
import subprocess
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from sma.api import create_app
from sma.media import probe
from sma.services.jobs import Clip, Problem


P = "/api/v1"
META = dict(
    action_id="test motion",
    view="front",
    side="left",
    source="synthetic fixture",
    consent=True,
    phase_ms=[800],
)


def wait(c, tid):
    for _ in range(350):
        r = c.get(P + "/tasks/" + tid).json()
        if r["status"] in ("failed", "completed", "cancelled"):
            return r
        time.sleep(0.05)
    pytest.fail("worker timed out")


def submit(c, path, video, meta=META, **extra):
    with video.open("rb") as f:
        return c.post(
            P + path,
            files={"file": ("input.mp4", f, "application/octet-stream")},
            data={"metadata": json.dumps(meta), **extra},
        )


def test_upload_reference_video(jobs, video):
    fields = dict(action_id="示范动作", view="front", side="left", source="教练拍摄")
    path = P + "/references/upload"
    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        def upload(data, content):
            return client.post(path, data=data, files={"file": ("demo.mp4", content, "video/mp4")})

        contents = video.read_bytes()
        assert upload(fields, b"invalid").status_code == 422
        assert upload(fields | {"consent": "false"}, contents).status_code == 422
        assert not jobs.store.rows("select id from media")

        response = upload(fields, contents)
        assert response.status_code == 202, response.text
        ref = response.json()
        rid = ref["reference_id"]
        assert ref["reference_version"] == 1
        assert wait(client, ref["task_id"])["review_status"] == "ready"
        practice_fields = dict(reference_id=rid, reference_version=1)
        practice_meta = fields | {"phase_ms": [800]}
        practice = submit(client, "/assessments", video, practice_meta, **practice_fields)
        assert practice.status_code == 202, practice.text
        task = wait(client, practice.json()["task_id"])
        assert task["status"] == "completed", task
        report = client.get(f"{P}/assessments/{task['assessment_id']}").json()
        assert report["score_status"] == "scored" and report["score"] == 100

        revision = upload(
            fields | {"reference_id": rid, "start_ms": 100, "end_ms": 1700, "phase_ms": [500, 1000]},
            contents,
        )
        assert revision.status_code == 202, revision.text
        assert revision.json()["reference_id"] == rid and revision.json()["reference_version"] == 2
        assert wait(client, revision.json()["task_id"])["review_status"] == "ready"
        versions = client.get(P + "/references?all_versions=true").json()
        meta = next(row["metadata"] for row in versions if row["version"] == 2)
        assert (meta["action_id"], meta["source"]) == (fields["action_id"], fields["source"])
        assert (meta["start_ms"], meta["end_ms"], meta["phase_ms"]) == (100, 1700, [500, 1000])
        assert [v["version"] for v in client.get(P + "/references").json()] == [2, 1]


def test_streaming_reference_and_practice(jobs, video, monkeypatch):
    import sma.api as api
    import sma.media as media

    headers = {"Content-Type": "application/octet-stream",
               "X-Clip-Metadata": json.dumps(META | {"action_id": "云手示范", "exercise": "generic"})}
    content = video.read_bytes()
    monkeypatch.setattr(api, "MAX_BYTES", len(content))
    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        ref_url = P + "/uploads/reference"
        assert client.post(ref_url, headers=headers, content=content + b"A").status_code == 413
        assert client.post(ref_url, headers=headers, content=iter([content, b"A"])).status_code == 413
        assert client.post(ref_url, headers=headers, content=b"bad video header!").status_code == 422
        assert client.post(ref_url, headers=headers | {"Content-Length": str(len(content))},
                           content=content[:-1]).status_code == 400
        assert client.post(ref_url, headers=headers | {"Content-Type": "text/plain"}, content=b"x").status_code == 415
        assert not jobs.store.rows("SELECT id FROM media")
        assert not list(jobs.store.root.glob("owners/*/originals/*"))
        response = client.post(ref_url, headers=headers, content=iter([content[:3], content[3:]]))
        assert response.status_code == 202, response.text
        ref = response.json()
        assert wait(client, ref["task_id"])["review_status"] == "ready"
        def should_reuse_timestamps(*args):
            pytest.fail("identical uploads should reuse verified media metadata")
        monkeypatch.setattr(media, "probe", should_reuse_timestamps)
        response = client.post(P + "/uploads/assessment", headers=headers, content=content,
                               params={"reference_id": ref["reference_id"], "reference_version": 1})
        assert response.status_code == 202, response.text
        result = wait(client, response.json()["task_id"])
        assert result["status"] == "completed"
        assert client.get(f"{P}/assessments/{result['assessment_id']}").json()["score"] == 100


def test_stream_is_consumed_incrementally_and_disconnect_rolls_back(jobs, video):
    import anyio
    from starlette.exceptions import HTTPException
    from starlette.requests import Request

    from sma.http_limits import receive_file
    from sma.media import MAX_BYTES

    content = video.read_bytes()
    # Large enough to flush the file's buffer before requesting the next chunk.
    chunk = content + b"\0" * (65536 - len(content))
    async def exercise():
        calls = 0
        async def receive():
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"type": "http.request", "body": chunk, "more_body": True}
            files = list(jobs.store.root.glob("owners/*/originals/.stage-*"))
            assert len(files) == 1 and files[0].stat().st_size == len(chunk)
            return {"type": "http.disconnect"}
        request = Request({"type": "http", "headers": [(b"content-type", b"application/octet-stream")]}, receive)
        with pytest.raises(HTTPException, match="上传已中断"):
            await receive_file(request, MAX_BYTES, jobs.store.upload, "local", "fixture", MAX_BYTES)
        assert calls == 2
    anyio.run(exercise)
    assert not list(jobs.store.root.glob("owners/*/originals/*"))
    assert not jobs.store.rows("SELECT id FROM task")


def test_long_and_single_frame_uploads(jobs, work):
    fields = dict(action_id="test", view="front", side="neutral", source="fixture", consent="true")
    path = work / "input.mp4"
    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        for frames in (14_460, 1):
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=s=180x220:r=60",
                 "-frames:v", str(frames), "-c:v", "libx264", "-preset", "ultrafast", str(path)],
                check=True,
            )
            # Analyze the last second of the long file, beyond the former probe cutoff.
            data = fields | {"start_ms": "240000"} if frames > 1 else fields
            with path.open("rb") as f:
                response = client.post(P + "/references/upload", files={"file": f}, data=data)
            assert response.status_code == 202, response.text
            task = wait(client, response.json()["task_id"])
            assert task["status"] == "completed", task
            assert task["review_status"] == "ready" and task["quality"]["has_skeleton"]
            meta = json.loads(jobs.store.one("SELECT meta FROM media ORDER BY rowid DESC")["meta"])
            assert len(meta["pts_ms"]) == frames
            assert meta["pts_ms"][-1] == round((frames - 1) * 1000 / 60)


def test_upload_size_boundary(jobs, video, monkeypatch):
    from sma import api, media

    assert media.MAX_BYTES == 100_000_000
    sample = video.read_bytes()
    monkeypatch.setattr(media, "MAX_BYTES", len(sample))
    fields = {"metadata": json.dumps(META)}
    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        accepted = submit(client, "/references", video)
        assert accepted.status_code == 202, accepted.text
        ref = accepted.json()
        assert wait(client, ref["task_id"])["review_status"] == "ready"
        client.post(f"{P}/references/{ref['reference_id']}/publish?version=1&confirmed=true").raise_for_status()

        for route, data in (
            ("/references", fields),
            ("/references/upload", {k: v for k, v in META.items() if k != "phase_ms"}),
            ("/assessments", fields | {"reference_id": ref["reference_id"], "reference_version": 1}),
        ):
            result = client.post(P + route, files={"file": ("over.mp4", sample + b"x")}, data=data)
            assert result.status_code == 413, result.text

        body = httpx.Request(
            "POST", "http://testserver", files={"file": ("test.mp4", sample)}, data=fields
        )
        payload = body.read()
        monkeypatch.setattr(api, "MAX_REQUEST_BYTES", len(payload) - 1)
        for content in (payload, iter([payload[:512], payload[512:]])):
            result = client.post(P + "/references", content=content,
                                 headers={"content-type": body.headers["content-type"]})
            assert result.status_code == 413, result.text
        assert len(jobs.store.rows("SELECT id FROM media")) == 1


def test_api_lifecycle(jobs, video):
    app = create_app(jobs=jobs, ui=False)
    with TestClient(app) as c:
        assert c.get(P + "/references").json() == []
        assert c.get(P + "/status").json()["provider"] == "fixture"
        assert not (jobs.store.root / "accounts.json").exists()
        assert submit(c, "/references", video, META | {"consent": False}).status_code == 422
        corrupt = c.post(
            P + "/references",
            files={"file": ("fake.mp4", b"invalid")},
            data={"metadata": json.dumps(META)},
        )
        assert corrupt.status_code == 422 and not jobs.store.rows("select id from media")
        ref = submit(c, "/references", video)
        assert ref.status_code == 202, ref.text
        r = ref.json()
        result = wait(c, r["task_id"])
        assert result.get("review_status") == "ready", result
        identity = dict(reference_id=r["reference_id"], reference_version=1)
        assert [v["reference_id"] for v in c.get(P + "/references").json()] == [r["reference_id"]]
        url = P + "/references/" + r["reference_id"]
        assert c.post(url + "/publish?version=1").status_code == 422
        assert c.post(url + "/publish?version=1&confirmed=true").status_code == 200

        def assessment():
            resp = submit(c, "/assessments", video, **identity)
            assert resp.status_code == 202, resp.text
            task = wait(c, resp.json()["task_id"])
            assert task["status"] == "completed", task
            base = P + "/assessments/" + task["assessment_id"]
            return task, base, c.get(base).json()

        t, base, data = assessment()
        assert data["score"] == 100 and data["annotated_media_id"], data.get("export_error")
        assert c.get(base + "/annotated", headers={"Range": "bytes=0-255"}).status_code == 206
        row = jobs.store.one("select * from assessment where id=?", (t["assessment_id"],))
        assert probe(Path(row["report"]))["pts_ms"] == probe(video)["pts_ms"]
        _, _, repeat = assessment()
        assert repeat["cache"]["pose"] and repeat["cache"]["score"] and repeat["cache"]["render"]
        previous, cfg = jobs.snapshot()
        cfg.weights["upper"] = 0.8
        changed = c.post(P + "/configs", json=cfg.model_dump())
        assert changed.status_code == 200, changed.text
        _, _, rescored = assessment()
        assert rescored["cache"]["alignment"] and not rescored["cache"]["score"]
        assert c.post(P + "/configs/" + previous + "/rollback").status_code == 200
        # A changed preprocessor requires a newly computed template.
        cfg.smoothing = "none"
        assert c.post(P + "/configs", json=cfg.model_dump()).status_code == 200
        assert submit(c, "/assessments", video, **identity).status_code == 409
        assert c.post(P + "/configs/" + previous + "/rollback").status_code == 200
        v2 = submit(c, "/references", video, reference_id=r["reference_id"]).json()
        assert v2["reference_version"] == 2
        assert wait(c, v2["task_id"])["review_status"] == "ready"
        assert c.post(url + "/disable?version=1").status_code == 200
        assert [v["version"] for v in c.get(P + "/references").json()] == [2]
        assert c.get(base + "/reference").status_code == 200
        assert c.get(base).json()["config_version"] == previous
        assert c.delete(P + "/tasks/" + t["task_id"]).status_code == 200
        assert c.get(base).status_code == 404


def test_legacy_storage_is_accessible_from_local_workspace(jobs, video, monkeypatch):
    # Seed the same storage namespaces and records as an installation from before
    # local mode. The directories referenced by SQLite must remain usable in place.
    with TestClient(create_app(jobs=jobs, ui=False)) as client:
        with monkeypatch.context() as legacy:
            legacy.setattr("sma.services.jobs.LOCAL_WORKSPACE", "admin")
            ref = submit(client, "/references", video).json()
            assert wait(client, ref["task_id"])["review_status"] == "ready"
            rid = ref["reference_id"]
            client.post(f"{P}/references/{rid}/publish?version=1&confirmed=true").raise_for_status()
            legacy.setattr("sma.services.jobs.LOCAL_WORKSPACE", "practice")
            task = submit(
                client, "/assessments", video, reference_id=rid, reference_version=1
            ).json()["task_id"]
            aid = wait(client, task)["assessment_id"]

        assert {t["task_id"] for t in client.get(P + "/tasks").json()} == {task, ref["task_id"]}
        assert client.get(f"{P}/assessments/{aid}").json()["score"] == 100
        for media in ("original", "reference", "annotated"):
            assert client.get(f"{P}/assessments/{aid}/{media}").status_code == 200
        newer = submit(client, "/references", video, reference_id=rid).json()
        assert newer["reference_version"] == 2
        assert wait(client, newer["task_id"])["review_status"] == "ready"
        client.delete(f"{P}/tasks/{task}").raise_for_status()
        assert not jobs.store.output("practice", aid).exists()
        assert client.get(f"{P}/assessments/{aid}").status_code == 404


def test_queue_cancel_restart_backpressure(jobs, video):
    clip = Clip.model_validate(META)
    jobs.queue_limit = 1

    def submit_one():
        with video.open("rb") as f:
            return jobs.submit("reference", f, clip)

    r = submit_one()
    with pytest.raises(Problem) as exc:
        submit_one()
    assert exc.value.status == 429 and len(jobs.store.rows("select * from media")) == 1
    jobs.cancel(r["task_id"])
    assert jobs.task(r["task_id"])["status"] == "cancelled"
    jobs.retry(r["task_id"])
    with jobs.store.transaction() as db:
        db.execute(
            "UPDATE task SET status='running',lease_until=0,after_at=0 WHERE id=?", (r["task_id"],)
        )
    jobs.start()
    try:
        for _ in range(300):
            if jobs.task(r["task_id"])["status"] == "completed":
                break
            time.sleep(0.04)
        assert jobs.task(r["task_id"])["status"] == "completed"
    finally:
        jobs.close()
    jobs.delete(r["task_id"])
    assert not jobs.store.rows("select * from media")
    assert not list(jobs.store.root.rglob("*.npz"))
