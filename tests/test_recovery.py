import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from sma.api import create_app
from sma.media import render
from test_system import META, P, submit, wait


def test_export_retry_and_running_cancel(jobs, video):
    # A registered adapter fails on its first call and can stall for cancellation.
    entered = threading.Event()
    call_count = 0

    def unstable(*args):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ValueError("injected encoder failure")
        if call_count == 2:
            entered.set()
            while True:
                args[-1]()
                time.sleep(0.03)
        render(*args)

    jobs.registry.add("render", "retry_fixture", "1", unstable)
    _, cfg = jobs.snapshot()
    cfg.render = "retry_fixture"
    jobs.activate(cfg)
    with TestClient(create_app(jobs=jobs, ui=False)) as c:
        r = submit(c, "/references", video).json()
        assert wait(c, r["task_id"])["review_status"] == "ready"
        c.post(
            P + "/references/" + r["reference_id"] + "/publish?version=1&confirmed=true"
        ).raise_for_status()
        ref = dict(reference_id=r["reference_id"], reference_version=1)
        job = submit(c, "/assessments", video, **ref).json()["task_id"]
        first = wait(c, job)
        assert first["status"] == "completed" and first["export_error"]
        url = P + "/assessments/" + first["assessment_id"]
        assert c.get(url).json()["score"] == 100
        assert c.get(url + "/annotated").status_code == 404
        c.post(P + "/tasks/" + job + "/retry").raise_for_status()
        assert entered.wait(8)
        in_progress = c.get(P + "/tasks/" + job).json()
        assert in_progress["status"] == "running" and in_progress["score_ready"]
        assert c.get(url).json()["export_status"] == "pending" and c.get(url + "/media").json()["annotated"] is None
        c.post(P + "/tasks/" + job + "/cancel").raise_for_status()
        assert wait(c, job)["status"] == "cancelled"
        snapshot = c.get(url).json()
        assert snapshot["score"] == 100 and snapshot["export_status"] == "cancelled"
        c.post(P + "/tasks/" + job + "/retry").raise_for_status()
        end = wait(c, job)
        assert end["status"] == "completed" and end["assessment_id"] == first["assessment_id"]
        assert c.get(url + "/annotated").status_code == 200


def test_concurrent_assessments(jobs, video):
    with TestClient(create_app(jobs=jobs, ui=False)) as c:
        r = submit(c, "/references", video).json()
        assert wait(c, r["task_id"])["review_status"] == "ready"
        c.post(
            P + "/references/" + r["reference_id"] + "/publish?version=1&confirmed=true"
        ).raise_for_status()

        def send(i):
            meta = META if i % 2 == 0 else META | {"side": "right"}
            return submit(
                c,
                "/assessments",
                video,
                meta,
                reference_id=r["reference_id"],
                reference_version=1,
            )

        for level in (1, 2, 4):
            with ThreadPoolExecutor(max_workers=level) as pool:
                responses = list(pool.map(send, range(level)))
            assert all(r.status_code in (202, 429) for r in responses)
            for response in responses:
                if response.status_code == 202:
                    t = wait(c, response.json()["task_id"])
                    assert t["status"] == "completed", t
                    report = c.get(P + "/assessments/" + t["assessment_id"]).json()
                    assert (
                        report["score"] == 100
                        if report["score_status"] == "scored"
                        else report["score"] is None
                    )
