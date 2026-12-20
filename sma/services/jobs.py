import json
import logging
import os
import shutil
import sqlite3
import threading
import time
from bisect import bisect_left
from typing import Literal

from pydantic import Field, model_validator

from ..algorithms.catalog import catalog
from ..algorithms.squat import is_squat
from ..algorithms.taichi_chapters import apply_titles
from ..algorithms.pose import CONTRAST_VERSION, ModelUnavailable
from ..settings import Settings, StrictModel, defaults, digest
from ..practice import practice_center_ms, practice_demonstration
from ..storage import Store, encode, lock_file, uid, write_json
from .pipeline import Incompatible, Pipeline


# New files share one local namespace. Older rows retain their original
# owner field so paths to already uploaded media and reports still resolve.
LOCAL_WORKSPACE = "local"
USABLE_REFERENCES = ("ready", "published")


class Problem(Exception):
    def __init__(self, status, detail):
        self.status, self.detail = status, detail
        super().__init__(detail)


class Cancelled(Exception):
    pass


class Shutdown(Exception):
    pass


class Clip(StrictModel):
    action_id: str = Field(min_length=1, max_length=100)
    exercise: Literal["auto", "taichi", "generic", "squat"] = "auto"
    view: str = Field(pattern="^(front|side|back)$")
    side: str = Field(pattern="^(left|right|neutral)$")
    start_ms: int = Field(0, ge=0)
    end_ms: int | None = Field(None, gt=0)
    phase_ms: list[int] = Field(default_factory=list, max_length=32)
    phase_names: list[str] = Field(default_factory=list, max_length=33)
    source: str = Field(min_length=1, max_length=200)
    consent: bool = True
    overrides: dict = Field(default_factory=dict)
    repeat_of: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    automatic_reference: bool = False

    @model_validator(mode="after")
    def check(self):
        if not self.consent:
            raise ValueError("需要视频使用授权")
        if self.phase_ms != sorted(set(self.phase_ms)):
            raise ValueError("阶段时间必须严格递增")
        if self.phase_names:
            self.phase_names = [s.strip() for s in self.phase_names]
            if len(self.phase_names) != len(self.phase_ms)+1 or any(not s or len(s)>100 for s in self.phase_names):
                raise ValueError("每个阶段须填写一个招式名，名称数量应比阶段分界点多一个")
        if not self.action_id.strip() or not self.source.strip():
            raise ValueError("请填写动作和来源")
        return self


class Jobs:
    def __init__(self, root, initial=None, registry=None, queue_limit=16):
        self.store = Store(root)
        self.registry = registry or catalog()
        cfg = initial or defaults()
        if not self.store.one("SELECT id FROM config WHERE active=1"):
            self.activate(cfg, validate=False)
        else:
            snapshot, cfg = self.snapshot()
            if snapshot != digest([cfg.model_dump(), self.registry.versions(cfg)]):
                self.activate(cfg, validate=False)
        self.policy = self.registry.get(cfg, "resources")(self.store)
        self.pipeline = Pipeline(self.store, self.registry, self.policy)
        self.queue_limit = queue_limit
        self.validation_slots = threading.BoundedSemaphore(max(1, (os.cpu_count() or 2) // 6))
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.workers = set()
        self.lock = threading.RLock()
        self.scheduler = None

    def sweep_interrupted_writes(self):
        # Only our single locked worker process can write these directories.
        owners = self.store.root / "owners"
        if not owners.exists():
            return
        indexed = {row["id"] for row in self.store.rows("SELECT id FROM media")}
        referenced = {
            json.loads(row["payload"])["media_id"]
            for row in self.store.rows("SELECT payload FROM task")
        }
        for row in self.store.rows("SELECT id,owner FROM media"):
            if row["id"] not in referenced:
                self.store.media_path(row["owner"], row["id"]).unlink(missing_ok=True)
                with self.store.transaction() as db:
                    db.execute("DELETE FROM media WHERE id=?", (row["id"],))
        for path in owners.glob("*/originals/*"):
            if path.is_file() and path.name not in indexed:
                path.unlink()
        for path in sorted(owners.rglob(".stage-*"), key=lambda p: len(p.parts), reverse=True):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)

    def activate(self, cfg, validate=True):
        versions = self.registry.versions(cfg)
        if validate:
            from ..verification import golden

            golden(cfg, self.registry)
            # New inference implementations must actually initialize and run.
            with self.policy.inference:
                self.pipeline.load_model(cfg)
        snapshot = digest([cfg.model_dump(), versions])
        with self.store.transaction() as db:
            db.execute("UPDATE config SET active=0")
            db.execute(
                "INSERT INTO config VALUES(?,?,?,1) ON CONFLICT(id) DO UPDATE SET active=1",
                (snapshot, encode(cfg.model_dump()), time.time()),
            )
        return snapshot

    def start(self):
        self.owner_lock = open(self.store.root / "service.lock", "a+b")
        try:
            lock_file(self.owner_lock)
        except OSError as e:
            self.owner_lock.close()
            raise RuntimeError("此存储目录已由其他服务进程打开") from e
        self.sweep_interrupted_writes()
        with self.store.transaction() as db:
            for interrupted in db.execute("SELECT * FROM task WHERE status='running' AND cancel=1"):
                self.stop_export(db, interrupted, "cancelled", "骨架导出已取消")
            # Re-evaluate historical quality rejections using their existing uploads.
            db.execute("""UPDATE task SET status='queued',stage='复核已有骨架',progress=0,
                          result=NULL,after_at=0,attempt=0 WHERE status='completed' AND id IN (
                          SELECT task FROM reference WHERE status='rejected'
                          AND json_extract(quality,'$.has_skeleton') IS NULL)""")
            db.execute("""UPDATE reference SET status='processing' WHERE status='rejected'
                          AND task IN (SELECT id FROM task WHERE status='queued')""")
            db.execute("""UPDATE task SET status=CASE WHEN cancel THEN 'cancelled' ELSE 'queued' END,
                          stage='恢复任务',lease_until=0 WHERE status='running'""")
        self.scheduler = threading.Thread(target=self.dispatch, name="sma-scheduler", daemon=True)
        self.scheduler.start()

    def close(self):
        self.stop.set()
        self.wake.set()
        if self.scheduler:
            self.scheduler.join()
        with self.lock:
            workers = list(self.workers)
        for w in workers:
            w.join()
        self.pipeline.close()
        if self.scheduler:
            self.owner_lock.close()

    def snapshot(self):
        row = self.store.one("SELECT * FROM config WHERE active=1")
        return row["id"], Settings.model_validate_json(row["data"])

    def require_ref(self, ref, version):
        row = self.store.one("SELECT * FROM reference WHERE id=? AND version=?", (ref, version))
        if not row:
            raise Problem(404, "参考版本不存在")
        if row["status"] not in USABLE_REFERENCES:
            raise Problem(409, "参考版本尚无可用骨架或已停用")
        return row

    def reference_config(self, row, cfg):
        saved = self.store.one("SELECT c.data FROM task t JOIN config c ON t.config=c.id WHERE t.id=?", (row["task"],))
        previous = Settings.model_validate_json(saved["data"])
        preprocess = ("pose", "device", "tracker", "sampling", "normalization", "smoothing", "features",
                      "fps", "confidence_min", "gap_ms", "smooth_ms", "sustained_ms", "motion_profile")
        if (any(getattr(cfg, k) != getattr(previous, k) for k in preprocess)
                or cfg.filter_parameters() != previous.filter_parameters()):
            raise Problem(409, "模板与当前预处理配置不兼容，请重建参考版本")
        return previous if cfg.motion_profile == "multichannel_v1" else cfg

    def repeat_target(self, clip, ref, version, reference):
        row = self.store.one("SELECT * FROM assessment WHERE id=?", (clip.repeat_of,))
        if not row or (row["ref"], row["version"]) != (ref, version):
            raise Problem(422, "复练需要沿用上次评分的参考版本")
        prior = json.loads(self.task(row["task"])["payload"])["meta"]
        report = json.loads(self.pipeline.historical_report_path(row).read_text(encoding="utf8"))
        demo = practice_demonstration(report, reference["action_id"])
        action = demo["action"] if demo["action"] in reference.get("phase_names", []) else prior["action_id"]
        if demo["phase"] is None or (clip.action_id, clip.view, clip.side) != (action, prior["view"], prior["side"]):
            raise Problem(422, "复练需要同一阶段、机位和方向")
        return demo | dict(assessment_id=clip.repeat_of, config_version=report["config_version"],
                           practice_center_ms=practice_center_ms(report, demo),
                           input_sha256=report["input_sha256"], scoring_version=report["provider_versions"].get("scoring"))

    def submit(self, kind, stream, clip, ref=None, version=None):
        owner = LOCAL_WORKSPACE
        config_id, cfg = self.snapshot()
        target = None
        if clip.repeat_of and kind != "assessment":
            raise Problem(422, "只有练习评分可指定上一遍的报告")
        candidates = None
        if kind == "assessment" and clip.automatic_reference and ref is None and version is None:
            from .reference_match import candidate_references

            if clip.overrides or clip.repeat_of:
                raise Problem(422, "自动识别不能覆盖评分配置或指定复练阶段")
            candidates = [row["task"] for _, row, *_ in candidate_references(self, cfg)]
            if not candidates:
                raise Problem(422, "请先导入可评分的太极示范，整套示范需标注招式名和分界点才能逐式识别")
            overrides = {}
            ref_args = clip.model_dump()
        elif kind == "assessment":
            row = self.require_ref(ref, version)
            ref_args = json.loads(row["meta"])
            if clip.repeat_of:
                target = self.repeat_target(clip, ref, version, ref_args)
            if clip.overrides:
                raise Problem(422, "练习视频沿用参考模板的配置覆盖")
            overrides = ref_args.get("overrides", {})
        else:
            overrides = clip.overrides
        allowed = {
            "motion_profile",
            "squat",
            "taichi_skeleton_weight",
            "taichi_form_weight",
            "weights",
            "tolerances",
            "alignment_scales",
            "phase_limit",
            "event_ratio",
            "coverage_min",
        }
        if set(overrides) - allowed:
            raise Problem(422, "参考动作覆盖参数超出允许范围")
        if overrides:
            cfg = Settings.model_validate(cfg.model_dump() | overrides)
            config_id = digest([cfg.model_dump(), self.registry.versions(cfg)])
        if cfg.motion_profile == "multichannel_v1" and is_squat(
            ref_args if kind == "assessment" else clip.model_dump()
        ):
            raise Problem(
                422, "多通道试评适用于太极拳或通用动作，请在侧面深蹲模板中选择骨架评分"
            )
        if kind == "assessment" and not candidates:
            cfg = self.reference_config(row, cfg)
            if cfg.motion_profile == "multichannel_v1":
                config_id = digest([cfg.model_dump(), self.registry.versions(cfg)])
        from ..media import MAX_BYTES

        if not self.validation_slots.acquire(blocking=False):
            raise Problem(429, "媒体校验繁忙，请稍后重试")
        try:
            with self.store.transaction() as db:
                self.room(db)
            mid, media = self.store.upload(stream, owner, clip.source, MAX_BYTES)
        finally:
            self.validation_slots.release()
        try:
            pts = media["pts_ms"]
            end = clip.end_ms or pts[-1] or media["duration_ms"]
            if end > media["duration_ms"] + 1 or end <= clip.start_ms:
                raise Problem(422, "动作片段超出视频边界或起止顺序错误")
            first = bisect_left(pts, clip.start_ms)
            if first == len(pts) or pts[first] > end:
                raise Problem(422, "所选片段中没有视频帧")
            if any(not 0 <= p <= media["duration_ms"] for p in clip.phase_ms):
                raise Problem(422, "阶段标记超出原视频时长")
            if kind != "reference" and any(not clip.start_ms < p < end for p in clip.phase_ms):
                raise Problem(422, "练习阶段标记必须在片段内")
            meta = clip.model_dump() | {"end_ms": end}
            if kind == "reference" and not meta["phase_ms"] and not meta.get("phase_names"):
                apply_titles(self.store.one("SELECT sha FROM media WHERE id=?", (mid,))["sha"], meta)
            task_id = uid()
            with self.store.transaction() as db:
                self.room(db)
                db.execute(
                    "INSERT OR IGNORE INTO config VALUES(?,?,?,0)",
                    (config_id, encode(cfg.model_dump()), time.time()),
                )
                if kind == "reference":
                    if (
                        ref
                        and not db.execute("SELECT 1 FROM reference WHERE id=?", (ref,)).fetchone()
                    ):
                        raise Problem(404, "参考模板不存在")
                    ref = ref or uid()
                    version = db.execute(
                        "SELECT coalesce(max(version),0)+1 FROM reference WHERE id=?", (ref,)
                    ).fetchone()[0]
                    db.execute(
                        "INSERT INTO reference VALUES(?,?,?,?,?,?, 'processing',NULL,NULL,NULL,NULL)",
                        (ref, version, owner, task_id, mid, encode(meta)),
                    )
                elif not candidates:
                    live = db.execute(
                        "SELECT status FROM reference WHERE id=? AND version=?", (ref, version)
                    ).fetchone()
                    if not live or live["status"] not in USABLE_REFERENCES:
                        raise Problem(409, "参考不可用或已停用")
                args = dict(
                    media_id=mid, meta=meta, ref=ref, version=version,
                    auto_segment=clip.start_ms == 0 and clip.end_ms is None,
                    preprocessing=CONTRAST_VERSION,
                )
                if kind == "assessment":
                    args["assessment"] = uid()
                    if candidates:
                        args["candidates"] = candidates
                    if target:
                        args["repeat_target"] = target
                db.execute(
                    """INSERT INTO task(id,owner,kind,payload,config,status,stage,created)
                              VALUES(?,?,?,?,?,'queued','等待处理',?)""",
                    (task_id, owner, kind, encode(args), config_id, time.time()),
                )
        except BaseException:
            with self.store.transaction() as db:
                db.execute("DELETE FROM media WHERE id=?", (mid,))
            self.store.media_path(owner, mid).unlink(missing_ok=True)
            raise
        self.wake.set()
        return dict(task_id=task_id, reference_id=ref, reference_version=version)

    def room(self, db):
        if (
            db.execute("SELECT count(*) FROM task WHERE status='queued'").fetchone()[0]
            >= self.queue_limit
        ):
            raise Problem(429, "队列已满，请稍后重试")
        if self.policy.capacity() == 0:
            raise Problem(503, "可用资源不足，请稍后重试")

    def dispatch(self):
        while not self.stop.is_set():
            self.wake.wait(0.4)
            self.wake.clear()
            with self.lock:
                self.workers = {t for t in self.workers if t.is_alive()}
                if self.workers:
                    with self.store.transaction() as db:
                        db.execute(
                            "UPDATE task SET lease_until=? WHERE status='running' AND lease_until<?",
                            (time.time() + 45, time.time() + 20),
                        )
                slots = self.policy.capacity() - len(self.workers)
                for _ in range(slots):
                    with self.store.transaction() as db:
                        row = db.execute(
                            "SELECT * FROM task WHERE status='queued' AND after_at<=? ORDER BY created LIMIT 1",
                            (time.time(),),
                        ).fetchone()
                        if not row:
                            break
                        db.execute(
                            """UPDATE task SET status='running',attempt=attempt+1,lease_until=?,
                                      error=NULL,error_code=NULL WHERE id=?""",
                            (time.time() + 45, row["id"]),
                        )
                    w = threading.Thread(target=self.execute, args=(dict(row),), daemon=True)
                    self.workers.add(w)
                    w.start()

    def execute(self, task):
        tid = task["id"]
        started = time.monotonic()
        ready_seconds = None
        last = [0.0]

        def tick(stage, progress):
            if self.stop.is_set():
                raise Shutdown()
            if time.monotonic() - last[0] < 0.15:
                return
            last[0] = time.monotonic()
            with self.store.transaction() as db:
                if db.execute("SELECT cancel FROM task WHERE id=?", (tid,)).fetchone()[0]:
                    raise Cancelled()
                db.execute(
                    "UPDATE task SET stage=?, progress=?, lease_until=? WHERE id=?",
                    (stage, progress, time.time() + 45, tid),
                )

        args = json.loads(task["payload"])

        def publish_score(report, export_file):
            nonlocal ready_seconds
            ready_seconds = round(time.monotonic() - started, 3)
            report["score_ready_seconds"] = ready_seconds
            with self.store.transaction() as db:
                if db.execute("SELECT cancel FROM task WHERE id=?", (tid,)).fetchone()[0]:
                    raise Cancelled()
                result = self.save_assessment(db, task, args, report, export_file)
                db.execute("UPDATE task SET result=?,stage='评分已就绪，正在导出骨架' WHERE id=?",
                           (encode(result), tid))

        logging.getLogger("sma").info(
            "task=%s kind=%s attempt=%d started", tid, task["kind"], task["attempt"] + 1
        )
        try:
            cfg = Settings.model_validate_json(
                self.store.one("SELECT data FROM config WHERE id=?", (task["config"],))["data"]
            )
            with self.policy.measure(tid, "task_total"):
                observed = None
                if args.get("candidates"):
                    from .reference_match import select_recording

                    with self.policy.measure(tid, "sequence_recognition"):
                        cfg, observed, reason = select_recording(self, task, args, cfg, tick)
                    if reason:
                        with self.store.transaction() as db:
                            if db.execute("SELECT cancel FROM task WHERE id=?", (tid,)).fetchone()[0]:
                                raise Cancelled()
                            db.execute("""UPDATE task SET status='completed',stage='未匹配到示范',
                                          progress=1,lease_until=0,result=? WHERE id=?""",
                                       (encode(dict(score_status="no_match", reason=reason)), tid))
                        return
                result = self.pipeline.run(task, cfg, args, tick, on_score=publish_score, observed=observed)
            with self.store.transaction() as db:
                if db.execute("SELECT cancel FROM task WHERE id=?", (tid,)).fetchone()[0]:
                    raise Cancelled()
                if task["kind"] == "reference":
                    db.execute(
                        "UPDATE reference SET status=?,signature=?,artifact=?,quality=? WHERE task=?",
                        (
                            result["review_status"],
                            result.pop("signature"),
                            result.pop("artifact"),
                            encode(result["quality"]),
                            tid,
                        ),
                    )
                else:
                    result["report"]["score_ready_seconds"] = (
                        ready_seconds if ready_seconds is not None else round(time.monotonic() - started, 3)
                    )
                    result = self.save_assessment(db, task, args, result["report"], result["export_file"])
                db.execute(
                    "UPDATE task SET status='completed',stage='完成',progress=1,lease_until=0,result=? WHERE id=?",
                    (encode(result), tid),
                )
            logging.getLogger("sma").info("task=%s completed", tid)
        except (Shutdown, Cancelled) as e:
            self.finish(tid, "queued" if isinstance(e, Shutdown) else "cancelled", None, None)
        except Exception as e:
            logging.getLogger("sma").exception("task %s failed", tid)
            recoverable = (
                isinstance(e, (MemoryError, sqlite3.OperationalError))
                or "out of memory" in str(e).lower()
            )
            if recoverable:
                self.policy.penalty_until = time.monotonic() + 60
            code = (
                "MODEL_UNAVAILABLE"
                if isinstance(e, ModelUnavailable)
                else "INCOMPATIBLE_TEMPLATE"
                if isinstance(e, Incompatible)
                else "RESOURCE_EXHAUSTED"
                if recoverable
                else "PROCESSING_FAILED"
            )
            self.finish(
                tid, "queued" if recoverable and task["attempt"] < 2 else "failed", code, str(e)
            )
        finally:
            self.wake.set()

    def save_assessment(self, db, task, args, report, export_file):
        aid = args["assessment"]
        write_json(self.store.output(task["owner"], aid) / "report.json", report)
        db.execute("INSERT OR REPLACE INTO assessment VALUES(?,?,?,?,?,?,?)",
                   (aid, task["owner"], args["media_id"], args["ref"], args["version"], task["id"], str(export_file)))
        keys = ("score_status", "assessment_status", "score_ready_seconds", "export_error", "export_status")
        return dict(assessment_id=aid, score_ready=True, **{key: report[key] for key in keys if key in report})

    def stop_export(self, db, task, status, reason):
        saved = json.loads(task["result"] or "{}")
        if saved.get("export_status") != "pending":
            return
        path = self.store.output(task["owner"], saved["assessment_id"]) / "report.json"
        saved.update(export_status=status, export_error=reason)
        data = json.loads(path.read_text(encoding="utf8"))
        data.update(export_status=status, export_error=reason)
        write_json(path, data)
        db.execute("UPDATE task SET result=? WHERE id=?", (encode(saved), task["id"]))

    def finish(self, tid, state, code, error):
        with self.store.transaction() as db:
            task = db.execute("SELECT * FROM task WHERE id=?", (tid,)).fetchone()
            if state != "queued" or task["cancel"]:
                self.stop_export(db, task, "cancelled" if task["cancel"] else "failed", error or "骨架导出已停止")
            db.execute(
                """UPDATE task SET status=CASE WHEN cancel THEN 'cancelled' ELSE ? END, stage=?,
                          lease_until=0,error_code=?,error=?,after_at=? WHERE id=?""",
                (state, state, code, error, time.time() + 2, tid),
            )
            db.execute(
                """UPDATE reference SET status=CASE WHEN (SELECT status FROM task WHERE id=?)='queued'
                          THEN 'processing' ELSE (SELECT status FROM task WHERE id=?) END WHERE task=?""",
                (tid, tid, tid),
            )

    def task(self, tid):
        row = self.store.one("SELECT * FROM task WHERE id=?", (tid,))
        if not row:
            raise Problem(404, "任务不存在")
        return row

    def cancel(self, tid):
        self.task(tid)
        with self.store.transaction() as db:
            task = db.execute("SELECT * FROM task WHERE id=? AND status='queued'", (tid,)).fetchone()
            if task:
                self.stop_export(db, task, "cancelled", "骨架导出已取消")
            db.execute(
                """UPDATE task SET cancel=1,status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END
                          WHERE id=? AND status IN ('running','queued')""",
                (tid,),
            )
            db.execute(
                "UPDATE reference SET status='cancelled' WHERE task=? AND (SELECT status FROM task WHERE id=?)='cancelled'",
                (tid, tid),
            )

    def retry(self, tid):
        with self.store.transaction() as db:
            row = db.execute("SELECT * FROM task WHERE id=?", (tid,)).fetchone()
            if not row:
                raise Problem(404, "任务不存在")
            export_error = row["result"] and json.loads(row["result"]).get("export_error")
            if row["attempt"] >= 4 or (
                row["status"] not in ("cancelled", "failed")
                and not (row["status"] == "completed" and export_error)
            ):
                raise Problem(409, "该任务不可重试")
            self.room(db)
            db.execute(
                "UPDATE task SET status='queued',stage='等待重试',cancel=0,progress=0,after_at=? WHERE id=?",
                (time.time() + min(8, 2 ** row["attempt"]), tid),
            )
            db.execute("UPDATE reference SET status='processing' WHERE task=?", (tid,))
        self.wake.set()

    def review(self, ref, version, publish):
        with self.store.transaction() as db:
            row = db.execute(
                "SELECT * FROM reference WHERE id=? AND version=?", (ref, version)
            ).fetchone()
            if not row:
                raise Problem(404, "参考不存在")
            if row["status"] not in (("ready", "disabled") if publish else USABLE_REFERENCES):
                raise Problem(409, "此参考版本无法执行当前审核操作")
            status = "published" if publish else "disabled"
            db.execute(
                "UPDATE reference SET status=?,reviewer=? WHERE id=? AND version=?",
                (status, LOCAL_WORKSPACE, ref, version),
            )
            db.execute(
                "INSERT INTO audit VALUES(?,?,?,?)",
                (time.time(), LOCAL_WORKSPACE, status, f"{ref}/{version}"),
            )
        return {"reference_id": ref, "version": version, "status": status}

    def delete(self, tid):
        row = self.task(tid)
        owner = row["owner"]
        args = json.loads(row["payload"])
        if row["kind"] == "reference" and self.store.one(
            "SELECT id FROM task WHERE kind='assessment' AND json_extract(payload,'$.ref')=? AND json_extract(payload,'$.version')=?",
            (args["ref"], args["version"]),
        ):
            raise Problem(409, "已有练习任务引用此版本，可先停用模板")
        with self.store.transaction() as db:
            current = db.execute("SELECT status FROM task WHERE id=?", (tid,)).fetchone()
            if not current or current[0] in ("running", "queued"):
                raise Problem(409, "请先取消任务并等待清理完成")
            media = db.execute("SELECT * FROM media WHERE id=?", (args["media_id"],)).fetchone()
            if row["kind"] == "reference":
                # Check dependencies under the same transaction as removal.
                if db.execute(
                    "SELECT 1 FROM task WHERE kind='assessment' AND json_extract(payload,'$.ref')=? AND json_extract(payload,'$.version')=?",
                    (args["ref"], args["version"]),
                ).fetchone():
                    raise Problem(409, "此版本已被引用")
                db.execute("DELETE FROM reference WHERE task=?", (tid,))
            db.execute("DELETE FROM assessment WHERE task=?", (tid,))
            db.execute("DELETE FROM task WHERE id=?", (tid,))
            db.execute("DELETE FROM media WHERE id=?", (media["id"],))
            self.store.media_path(owner, media["id"]).unlink(missing_ok=True)
            if "assessment" in args:
                out = self.store.output(owner, args["assessment"])
                if out.exists():
                    shutil.rmtree(out)
            if not db.execute(
                "SELECT 1 FROM media WHERE owner=? AND sha=?", (owner, media["sha"])
            ).fetchone():
                cache = self.store.cache(owner, media["sha"])
                if cache.exists():
                    shutil.rmtree(cache)
            db.execute("INSERT INTO audit VALUES(?,?,?,?)", (time.time(), owner, "delete", tid))
