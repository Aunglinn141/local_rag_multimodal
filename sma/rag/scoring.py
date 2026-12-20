"""Adapter to the independent scoring API. Only explicit practice uploads cross this boundary."""

from contextlib import closing
import hashlib
import json
import os
import threading
from pathlib import Path

import httpx

from .contracts import Comparison, Question


class ScoringError(RuntimeError):
    def __init__(self, message, status=503):
        super().__init__(message)
        self.status = status


def expert_feedback(report, path):
    """Match curator-supplied rules to this exact template version and measured event."""
    if not path:
        return []
    rules = json.loads(Path(path).read_text(encoding="utf8"))

    def key(item):
        return tuple(
            item.get(k)
            for k in (
                "reference_id",
                "reference_version",
                "action_id",
                "phase_id",
                "rule_id",
            )
        )

    index = {}
    for rule in rules:
        if (
            rule.get("approved") is True
            and all(v is not None for v in key(rule))
            and rule.get("source")
            and rule.get("advice")
        ):
            index.setdefault(key(rule), []).append(rule)
    matched = []
    for event in report["events"]:
        if event.get("body_part") == "flow":
            continue
        event_key = key(
            {
                **event,
                "reference_id": report["reference_id"],
                "reference_version": report["reference_version"],
            }
        )
        for rule in index.get(event_key, []):
            if event.get("phase_source")=="reference_progress" and rule.get("phase_source")!="reference_progress":
                continue
            matched.append(
                dict(
                    advice=rule["advice"],
                    source=rule["source"],
                    rule_id=event["rule_id"],
                    start_ms=event["start_ms"],
                    reference_key_ms=event["reference_key_ms"],
                )
            )
            if len(matched) >= 3:
                return matched
    return matched


class Scoring:
    def __init__(self, library, client=None):
        self.library = library
        self.base = os.environ.get("SMA_SCORE_URL", "http://127.0.0.1:7860").rstrip("/")
        self.client = client or httpx.Client(
            base_url=self.base + "/api/v1/", timeout=httpx.Timeout(120, connect=3)
        )
        self.submit_lock = threading.Lock()

    def request(self, method, path, **kwargs):
        try:
            response = self.client.request(method, path, **kwargs)
            if response.is_error:
                detail = response.json().get("detail")
                raise ScoringError(
                    detail if isinstance(detail, str) else "评分服务无法处理该请求",
                    response.status_code,
                )
            return response.json()
        except httpx.HTTPError as exc:
            raise ScoringError(
                "无法连接独立评分服务，请运行 python app.py 后重试"
            ) from exc
        except ValueError as exc:
            raise ScoringError(
                "评分服务返回了无效的数据，请检查 SMA_SCORE_URL"
            ) from exc

    def references(self):
        return [r for r in self.request("GET", "references") if r["taichi"]]

    def posture(self, jpeg):
        return self.request(
            "POST",
            "taichi/posture",
            files={"file": ("practice.jpg", jpeg, "image/jpeg")},
        )

    def check(self, question: Question, asset):
        if asset is None:
            return dict(
                status="needs_practice",
                reason=(
                    "请通过输入框的「＋」上传你想分析的练习。想看定格姿态，可以发一张手脚都入镜的照片。"
                    "想看动作衔接，请用固定机位录下这段动作的起势到收势。"
                ),
            )
        if asset["kind"] == "image":
            return self.posture(
                self.library.picture(asset["id"], 0, library_only=False)
            )
        comparison = question.comparison
        automatic = comparison is None
        if asset["suffix"] == ".wmv":
            return dict(
                status="unsupported",
                reason="资料库可读取 WMV。为练习视频评分时，请上传 MP4、MOV、WebM、MKV 或 AVI。",
            )
        identity = [self.base, asset["id"], "auto-tai-chi-v1" if automatic else comparison.model_dump(exclude_none=True)]
        context = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()
        if question.task_id:
            matched = self.library.rows(
                """SELECT 1 FROM scoring_task WHERE task_id=?
                                           AND (request_key=? OR request_key LIKE ?)""",
                (question.task_id, context, context + ":%"),
            )
            if not matched:
                raise ScoringError("评分任务与本次练习或模板不匹配", 422)
            return self.result(question.task_id)
        status = self.request("GET", "status")
        key = context + ":" + status["config"]
        if status.get("taichi_version"):
            key += ":" + status["taichi_version"]
        if status.get("frame_pair_version"):
            key += ":" + status["frame_pair_version"]
        if status.get("recognition_version"):
            key += ":" + status["recognition_version"] + ":" + status.get("visual_motion_version", "")
        with self.submit_lock:
            references = self.references()
            if automatic:
                if not references:
                    return dict(status="no_match", score=None, reason="目前没有可用的太极示范，暂时无法生成动作对照图。")
                versions = sorted((r["reference_id"], r["version"], r["status"]) for r in references)
                key += ":" + hashlib.sha256(json.dumps(versions).encode()).hexdigest()
            else:
                reference = next((r for r in references if (r["reference_id"], r["version"])
                                  == (comparison.reference_id, comparison.version)), None)
                if reference is None:
                    raise ScoringError("指定的太极示范版本已不可用", 422)
                if reference.get("quality", {}).get("motion_profile"):
                    key += ":" + reference["status"]
            saved = self.library.rows(
                "SELECT task_id FROM scoring_task WHERE request_key=?", (key,)
            )
            if saved:
                tid = saved[0]["task_id"]
                try:
                    return self.result(tid)
                except ScoringError as exc:
                    if exc.status != 404:
                        raise
            sequence = automatic and status.get("recognition_version")
            if automatic and not sequence:
                frames = self.library.frames(asset["id"], overview=True)
                selected = self.request("POST", "taichi/match-reference",
                                        files=[("files", ("frame.jpg", f["jpeg"], "image/jpeg")) for f in frames])
                if not selected["comparison"]:
                    return dict(status="no_match", score=None, reason=selected["reason"])
                comparison = Comparison.model_validate(selected["comparison"])
            data = dict(source=asset["name"][:200], consent=True)
            if not sequence:
                metadata = dict(**data, action_id=comparison.action_id, exercise="taichi",
                                view=comparison.view, side=comparison.side, automatic_reference=automatic)
                if comparison.repeat_of:
                    metadata["repeat_of"] = comparison.repeat_of
                data = dict(reference_id=comparison.reference_id, reference_version=comparison.version,
                            metadata=json.dumps(metadata, ensure_ascii=False))
            path = self.library.root / "uploads" / (asset["id"] + asset["suffix"])
            with path.open("rb") as stream:
                submitted = self.request(
                    "POST",
                    "taichi/recognize" if sequence else "assessments",
                    files={"file": (asset["name"], stream)},
                    data=data,
                )
            tid = submitted["task_id"]
            with closing(self.library.connect()) as db, db:
                db.execute(
                    "INSERT OR REPLACE INTO scoring_task VALUES(?,?)", (key, tid)
                )
        return self.result(tid)

    def result(self, tid):
        task = self.request("GET", "tasks/" + tid)
        if task.get("score_ready") and task.get("assessment_id"):
            return self.assessment(task["assessment_id"]) | {"task_id": tid}
        if task["status"] in {"queued", "running"}:
            return dict(status="pending", task_id=tid, reason=task["stage"])
        if task.get("score_status") == "no_match":
            return dict(status="no_match", score=None, reason=task["reason"], task_id=tid)
        if task["status"] != "completed":
            return dict(
                status=task["status"],
                assessment_status=task.get("assessment_status"),
                task_id=tid,
                reason=task.get("error") or "评分任务已停止",
            )
        return self.assessment(task["assessment_id"]) | {"task_id": tid}

    def assessment(self, aid):
        path = "assessments/" + aid
        report = self.request("GET", path, params={"include_demonstration": "true"})
        demo = report.get("demonstration", {"action": "所选参考", "phase": None})
        if demo:
            video_url = self.base + "/api/v1/" + path + "/reference"
            if demo.get("phase") is not None:
                video_url += "?phase=" + str(demo["phase"])
            demo = demo | {"url": video_url}
            if demo.get("practice_interval_ms"):
                demo["url"] += "&paired=true"
                demo["practice_url"] = self.base + "/api/v1/" + path + "/original?phase=" + str(demo["phase"])
        try:
            rules = expert_feedback(report, os.environ.get("SMA_EXPERT_RULES"))
        except (OSError, ValueError, AttributeError, TypeError):
            rules = []
        tai, motion = report.get("taichi", {}), report.get("motion", {})
        phases = tai.get("phases", motion.get("taichi_phases", []))
        form_checks = [
            dict(phase=p["index"], name=p.get("name"), **c)
            for p in phases if p.get("matched_frames") for c in p.get("checks", [])
            if c.get("score") is not None or c["status"] in {"insufficient_visibility", "reference_visibility"}
        ]
        measured = sorted((c for c in form_checks if c["score"] is not None), key=lambda c: c["score"])
        unmeasured = [c for c in form_checks if c["score"] is None]
        highlights = measured[:2] if unmeasured else measured[:3]
        highlights.extend(unmeasured[:3 - len(highlights)])
        pictures = {}
        if "frame_pairs" in report and (tai or phases or report.get("reference_selection") == "automatic"):
            pictures["frame_pairs"] = [
                pair | {side: pair[side] | {"url": f"{self.base}/api/v1/{path}/frames/{i}/{side}.jpg"}
                        for side in ("practice", "reference")} for i, pair in enumerate(report["frame_pairs"])
            ]
        return dict(
            status=report["score_status"],
            assessment_status=report.get("assessment_status"),
            profile=report.get("motion", {}).get("profile"),
            channel_coverage=report.get("motion", {}).get("coverage"),
            definition=report.get("definition"),
            expert_feedback=rules,
            reference_coverage=tai.get("reference_coverage", motion.get("reference_coverage")),
            matched_forms=list(dict.fromkeys(p["name"] for p in phases if p.get("name") and p.get("score") is not None)),
            form_checks=highlights,
            score=report["score"],
            reference_selection=report.get("reference_selection", "manual"),
            reference_name=report.get("reference_name"),
            recognition=report.get("recognition"),
            visual_motion=report.get("visual_motion"),
            **pictures,
            reason=report.get("reason"),
            subscores=report["subscores"],
            events=report["events"][:5],
            segments=report.get("taichi", {}).get("assessed_segments"),
            skeleton_segments=report.get("motion", {}).get("skeleton_segments"),
            reference_id=report["reference_id"],
            reference_version=report["reference_version"],
            assessment_id=aid,
            repeat_settings=report.get("repeat_settings"), repeat_comparison=report.get("repeat_comparison"),
            demonstration=demo,
            report_url=self.base + "/ui/?assessment=" + aid,
        )

    def poll(self, tid):
        if not self.library.rows("SELECT 1 FROM scoring_task WHERE task_id=?", (tid,)):
            raise KeyError("未找到此问答的评分任务")
        task = self.request("GET", "tasks/" + tid)
        return {key: task.get(key) for key in ("status", "stage", "progress", "error", "score_ready", "assessment_id")}
