from contextlib import asynccontextmanager
import json
import os
import threading
from typing import Literal
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, ValidationError
from .http_limits import UploadLimit, receive_file
from .media import MAX_BYTES, MediaError, VideoTooLarge, encode_webm, preview_path, reference_preview
from .storage import atomic, workspace_signature
from .services.jobs import Clip, Jobs, Problem, USABLE_REFERENCES
from .practice import UnmeasuredPhase, compare_repeat, practice_demonstration
from .algorithms.pose import ModelUnavailable
from .algorithms import recognition, squat, taichi, visual_motion
from .algorithms.schema import JOINTS, Uncomparable
from .services.live import CameraSession
from .services.frame_review import render_stills, review_manifest
from .settings import Settings, SquatSettings


# Reserve space for multipart boundaries and metadata around a full-size file.
MAX_REQUEST_BYTES = MAX_BYTES + 1024**2
REQUEST_TOO_LARGE = "上传请求过大，单个视频文件最大为 100 MB"
VIDEO_DESCRIPTION = "视频时长不限，单个文件最大为 100 MB（100,000,000 字节）"


class ReferenceSubmission(BaseModel):
    task_id: str
    reference_id: str
    reference_version: int


def create_app(root=None, *, ui=True, jobs=None):
    jobs = jobs or Jobs(root or os.environ.get("SMA_DATA", "runtime"))
    store = jobs.store
    playback_lock = threading.Lock()
    # Interactive excerpts must remain playable while the full skeleton export occupies the encoder.
    preview_lock = threading.Lock()
    skeleton_lock = threading.Lock()
    still_locks = {side: threading.Lock() for side in ("practice", "reference")}
    camera_lock = threading.Lock()
    camera = None

    @asynccontextmanager
    async def lifespan(app):
        jobs.start()
        try:
            yield
        finally:
            if camera:
                camera.stop()
                for thread in camera.threads:
                    thread.join(timeout=3)
            jobs.close()

    app = FastAPI(title="二维动作评分", version="1.0", lifespan=lifespan)
    app.add_middleware(UploadLimit, limit=lambda: MAX_REQUEST_BYTES, detail=REQUEST_TOO_LARGE)
    app.state.jobs = jobs

    @app.middleware("http")
    async def local_requests(request, call_next):
        path = request.url.path
        # Gradio is a UI shell. Media is served by ID through the REST routes.
        if path.startswith(("/ui/file", "/ui/stream", "/ui/upload", "/ui/proxy")):
            return JSONResponse({"detail": "资源不存在"}, status_code=404)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
                return JSONResponse({"detail": "来源不匹配"}, status_code=403)
        response = await call_next(request)
        if path in ("/ui/", "/ui"):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self' data: blob:; script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'self'"
            )
        response.headers["Cache-Control"] = (
            "private, no-store" if not path.startswith("/ui/assets/") else "private, max-age=3600"
        )
        return response

    @app.exception_handler(Problem)
    async def problem(request, e):
        return JSONResponse(
            {"detail": e.detail},
            status_code=e.status,
            headers={"Retry-After": "3"} if e.status in (429, 503) else None,
        )

    @app.exception_handler(MediaError)
    async def media_error(request, e):
        status_code = 413 if isinstance(e, VideoTooLarge) else 422
        return JSONResponse({"detail": str(e)}, status_code=status_code)

    @app.exception_handler(ValidationError)
    async def invalid(request, e):
        return JSONResponse({"detail": str(e)}, status_code=422)

    def report_row(aid):
        row = store.one("SELECT * FROM assessment WHERE id=?", (aid,))
        if not row:
            raise Problem(404, "报告不存在")
        return row

    @app.exception_handler(UnmeasuredPhase)
    async def missing_phase(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    def assessment_reference(row):
        return store.one("SELECT * FROM reference WHERE id=? AND version=?", (row["ref"], row["version"]))

    def public_task(row):
        keys = (
            "kind",
            "status",
            "stage",
            "progress",
            "attempt",
            "error_code",
            "error",
            "created",
            "lease_until",
        )
        return dict(
            task_id=row["id"],
            **({"assessment_status": "FAILED"} if row["kind"]=="assessment" and row["status"]=="failed" else {}),
            cancel_requested=bool(row["cancel"]),
            **{k: row[k] for k in keys},
            **(json.loads(row["result"]) if row["result"] else {}),
        )

    prefix = "/api/v1"

    @app.post(prefix + "/live/squat", status_code=201)
    def start_camera(
        reference_id: str | None = None,
        version: int | None = None,
        camera_index: int = Query(0, ge=0, le=15),
    ):
        return open_camera("squat", reference_id, version, camera_index)

    @app.post(prefix + "/live/taichi", status_code=201)
    def start_taichi(
        reference_id: str | None = None,
        version: int | None = None,
        camera_index: int = Query(0, ge=0, le=15),
    ):
        return open_camera("taichi", reference_id, version, camera_index)

    def open_camera(exercise, reference_id, version, camera_index):
        nonlocal camera
        _, cfg = jobs.snapshot()
        template = {"kind": "taichi"} if exercise == "taichi" else None
        if (reference_id is None) != (version is None):
            raise Problem(422, "请同时指定参考模板和版本")
        if reference_id is not None:
            ref = jobs.require_ref(reference_id, version)
            row = store.one(
                "SELECT c.data FROM config c JOIN task t ON t.config=c.id WHERE t.id=?",
                (ref["task"],),
            )
            cfg = Settings.model_validate_json(row["data"])
            if exercise == "taichi":
                if not taichi.applies(json.loads(ref["meta"])):
                    raise Problem(409, "请选择太极参考版本")
                try:
                    template["profile"] = jobs.pipeline.taichi_template(ref, cfg)
                    template["signature"] = ref["signature"]
                    template["versions"] = jobs.registry.versions(cfg)
                except Uncomparable as exc:
                    raise Problem(409, str(exc)) from exc
            else:
                template = json.loads(ref["quality"]).get("squat_template")
                if not template or template.get("version") != squat.VERSION:
                    raise Problem(409, "此参考版本缺少可用的侧面深蹲模板")
                cfg.squat = SquatSettings.model_validate(template["config"])
        with camera_lock:
            if camera and any(t.is_alive() for t in camera.threads):
                raise Problem(409, "摄像头正在使用，请先停止当前实时练习")
            camera = CameraSession(
                cfg,
                template,
                jobs.registry.get(cfg, "pose"),
                jobs.policy.inference,
                camera_index,
                expected_hash=template.get("model_hash") if template else None,
            )
            camera.start()
            return {"session_id": camera.id}

    def camera_session(sid):
        with camera_lock:
            if not camera or sid != camera.id:
                raise Problem(404, "实时练习不存在")
            return camera

    @app.get(prefix + "/live/squat/{sid}")
    @app.get(prefix + "/live/taichi/{sid}")
    def camera_frame(sid: str, after: int = 0, shown: int = 0):
        return camera_session(sid).poll(after, shown)

    @app.post(prefix + "/live/squat/{sid}/stop")
    @app.post(prefix + "/live/taichi/{sid}/stop")
    def stop_camera(sid: str):
        camera_session(sid).stop()
        return {"stopped": True}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def home():
        return RedirectResponse("/ui/" if ui else "/docs")

    @app.get(prefix + "/status")
    def status(response: Response):
        response.headers["X-SMA-Workspace"] = workspace_signature(store.root, ui)
        config_id, cfg = jobs.snapshot()
        return {"config": config_id, "provider": cfg.pose, "skeleton_playback": True, "stream_upload": True,
                "skeleton_joints": len(JOINTS) if cfg.pose in ("rtmw", "mediapipe", "mediapipe_lite") else None,
                "motion_profiles": ["skeleton", "multichannel_v1"], "taichi_version": taichi.VERSION,
                "frame_pair_version": taichi.FRAME_PAIR_VERSION,
                "recognition_version": recognition.VERSION, "visual_motion_version": visual_motion.VERSION,
                "rag_url": os.environ.get("SMA_RAG_URL", "http://127.0.0.1:7861/")}

    @app.post(prefix + "/taichi/posture", summary="测量单张练习照片的可见关节角")
    def posture(file: UploadFile = File()):
        from .services.posture import measure_posture

        try:
            return measure_posture(jobs, file.file)
        except ValueError as exc:
            raise Problem(422, str(exc)) from exc
        except ModelUnavailable as exc:
            raise Problem(503, str(exc)) from exc

    @app.post(prefix + "/taichi/recognize", status_code=202, summary="自动识别太极招式、匹配示范并评分")
    def recognize_video(
        file: UploadFile = File(description=VIDEO_DESCRIPTION),
        start_ms: int = Form(0, ge=0),
        end_ms: int | None = Form(None, gt=0),
        source: str = Form("本人上传", min_length=1, max_length=200),
        consent: bool = Form(True),
    ):
        # Action, view and side are set by the selected recording before scoring.
        clip = Clip(action_id="太极拳", exercise="taichi", view="front", side="neutral",
                    start_ms=start_ms, end_ms=end_ms, source=source, consent=consent,
                    automatic_reference=True)
        submitted = jobs.submit("assessment", file.file, clip)
        return {"task_id": submitted["task_id"]}

    @app.post(prefix + "/taichi/match-reference", summary="按视频抽帧自动匹配太极示范")
    def match_video_reference(files: list[UploadFile] = File()):
        from .services.reference_match import match_reference

        if not 1 <= len(files) <= 8:
            raise Problem(422, "请提供一至八张按原视频顺序排列的抽帧")
        try:
            return match_reference(jobs, [file.file for file in files])
        except ModelUnavailable as exc:
            raise Problem(503, str(exc)) from exc
        except ValueError as exc:
            raise Problem(422, str(exc)) from exc

    @app.post(prefix + "/references", status_code=202, response_model=ReferenceSubmission)
    def reference(
        file: UploadFile = File(description=VIDEO_DESCRIPTION),
        metadata: str = Form(),
        reference_id: str | None = Form(None),
    ):
        return jobs.submit("reference", file.file, Clip.model_validate_json(metadata), reference_id)

    @app.post(prefix + "/uploads/{kind}", status_code=202, response_model=ReferenceSubmission,
              summary="流式上传示范或练习视频", description=VIDEO_DESCRIPTION,
              openapi_extra={"requestBody": {"required": True, "content": {
                  "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
              }}})
    async def stream_video(
        kind: Literal["reference", "assessment"], request: Request,
        x_clip_metadata: str = Header(description="Clip 元数据 JSON，非 ASCII 字符使用 JSON Unicode 转义"),
        reference_id: str | None = None, reference_version: int | None = Query(None, ge=1),
    ):
        clip = Clip.model_validate_json(x_clip_metadata)
        if kind == "assessment" and (not reference_id or reference_version is None):
            raise Problem(422, "请选择参考模板和版本")
        if kind == "reference" and reference_version is not None:
            raise Problem(422, "新参考的版本号由服务分配")

        def submit(chunks):
            return jobs.submit(kind, chunks, clip, reference_id, reference_version)

        return await receive_file(request, MAX_BYTES, submit)

    @app.post(
        prefix + "/references/upload",
        status_code=202,
        response_model=ReferenceSubmission,
        summary="上传标准示范视频",
        description="选择本地视频文件并填写表单。提交后使用 task_id 查询处理进度，审核通过后可发布该模板版本。",
    )
    def upload_reference_video(
        file: UploadFile = File(description=VIDEO_DESCRIPTION),
        action_id: str = Form(description="动作名称或编号"),
        view: Literal["front", "side", "back"] = Form(description="拍摄视角"),
        side: Literal["left", "right", "neutral"] = Form(description="动作侧别"),
        source: str = Form(description="视频来源"),
        consent: bool = Form(True),
        exercise: Literal["auto", "taichi", "generic", "squat"] = Form("auto", description="太极阶段评估选 taichi"),
        motion_profile: Literal["skeleton", "multichannel_v1"] | None = Form(None, description="多通道试评选 multichannel_v1，省略时沿用工作台配置"),
        reference_id: str | None = Form(None, description="上传已有模板的新版本时填写"),
        start_ms: int = Form(0, description="起点毫秒数。起点为零且省略终点时自动识别动作片段"),
        end_ms: int | None = Form(None, description="手动指定终点，单位为原视频毫秒"),
        phase_ms: list[int] = Form(
            default_factory=list, description="阶段标记，每个时间点单独传入，单位为毫秒"
        ),
        phase_names: list[str] = Form(default_factory=list, description="按阶段顺序填写招式名，可省略"),
    ):
        clip = Clip(
            action_id=action_id,
            exercise=exercise,
            view=view,
            side=side,
            source=source,
            consent=consent,
            start_ms=start_ms,
            end_ms=end_ms,
            phase_ms=phase_ms,
            phase_names=phase_names,
            overrides={"motion_profile": motion_profile} if motion_profile is not None else {},
        )
        return jobs.submit("reference", file.file, clip, reference_id)

    @app.get(prefix + "/references")
    def references(all_versions: bool = False):
        sql = "SELECT id, version, meta, status, quality, reviewer, task FROM reference"
        params = ()
        if not all_versions:
            sql += " WHERE status IN (?,?)"
            params = USABLE_REFERENCES
        rows = store.rows(sql + " ORDER BY rowid DESC", params)
        return [
            dict(
                reference_id=r["id"],
                version=r["version"],
                metadata=json.loads(r["meta"]),
                taichi=taichi.applies(json.loads(r["meta"])),
                status=r["status"],
                quality=json.loads(r["quality"] or "{}"),
                reviewer=r["reviewer"],
                task_id=r["task"],
            )
            for r in rows
        ]

    @app.post(prefix + "/references/{rid}/publish")
    def publish(rid: str, version: int, confirmed: bool = False):
        if not confirmed:
            raise Problem(422, "请确认动作、视角、方向和阶段已经审核")
        row = store.one(
            "SELECT t.config, r.meta FROM reference r JOIN task t ON r.task=t.id WHERE r.id=? AND r.version=?",
            (rid, version),
        )
        if row:
            previous = Settings.model_validate_json(
                store.one("SELECT data FROM config WHERE id=?", (row["config"],))["data"]
            )
            _, current = jobs.snapshot()
            stages = (
                "pose",
                "device",
                "fps",
                "tracker",
                "sampling",
                "features",
                "smoothing",
                "normalization",
                "gap_ms",
                "smooth_ms",
                "confidence_min",
                "sustained_ms",
            )
            if any(getattr(previous, k) != getattr(current, k) for k in stages):
                raise Problem(409, "当前配置需要重建模板")
        return jobs.review(rid, version, True)

    @app.post(prefix + "/references/{rid}/disable")
    def disable(rid: str, version: int):
        return jobs.review(rid, version, False)

    def playback_file(source, destination, webm, mime="video/mp4"):
        if not webm:
            return FileResponse(source, media_type=mime)
        if not destination.is_file():
            with playback_lock:
                if not destination.is_file():
                    with atomic(destination) as tmp:
                        encode_webm(source, tmp)
        return FileResponse(destination, media_type="video/webm")

    def original(mid, webm):
        media = store.one("SELECT * FROM media WHERE id=?", (mid,))
        fmt = json.loads(media["meta"])["container"]
        mime = "video/mp4" if "mov" in fmt else "video/webm" if "webm" in fmt else "video/x-msvideo"
        dest = store.cache(media["owner"], media["sha"]) / "original-playback.webm"
        return playback_file(store.media_path(media["owner"], mid), dest, webm, mime)

    @app.get(prefix + "/references/{rid}/media")
    def reference_media(rid: str, version: int, playback: Literal["webm"] | None = None):
        r = store.one("SELECT * FROM reference WHERE id=? AND version=?", (rid, version))
        if not r:
            raise Problem(404, "参考不存在")
        if r["status"] in ("ready", "published", "disabled"):
            return reviewed_clip(r, playback)

        segment = json.loads(r["quality"] or "{}").get("action_segment")
        if not segment:
            return original(r["media"], playback)
        return clip_interval(r, segment, playback)

    def clip_interval(record, segment, playback):
        media = store.one("SELECT * FROM media WHERE id=?", (record["media"],))
        path = preview_path(store.cache(media["owner"], media["sha"]), *segment)
        if not path.is_file():
            with preview_lock:
                if not path.is_file():
                    with atomic(path) as tmp:
                        reference_preview(
                            store.media_path(media["owner"], media["id"]), tmp,
                            json.loads(media["meta"]), *segment, lambda: None,
                        )
        return playback_file(path, path.with_suffix(".webm"), playback)

    def reviewed_clip(row, webm):
        meta = json.loads(row["meta"])
        if not row["artifact"]:
            raise Problem(404, "审核片段尚未就绪")
        quality = json.loads(row["quality"] or "{}")
        segment = quality.get("action_segment", [meta["start_ms"], meta["end_ms"]])
        if not segment:
            return original(row["media"], webm)
        path = preview_path(Path(row["artifact"]).parent, *segment)
        if not path.is_file():
            raise Problem(404, "审核片段不可用")
        return playback_file(path, path.with_suffix(".webm"), webm)

    @app.post(prefix + "/assessments", status_code=202)
    def assess(
        reference_id: str = Form(),
        reference_version: int = Form(),
        file: UploadFile = File(description=VIDEO_DESCRIPTION),
        metadata: str = Form(),
    ):
        return jobs.submit(
            "assessment",
            file.file,
            Clip.model_validate_json(metadata),
            reference_id,
            reference_version,
        )

    @app.get(prefix + "/tasks")
    def tasks():
        return [
            public_task(row)
            for row in store.rows("SELECT * FROM task ORDER BY created DESC LIMIT 100")
        ]

    @app.get(prefix + "/tasks/{tid}")
    def task(tid: str):
        return public_task(jobs.task(tid))

    @app.get(prefix + "/tasks/{tid}/skeleton", summary="查看全片人物骨架和遮挡预测")
    def skeleton(tid: str, playback: Literal["webm"] | None = None):
        with skeleton_lock:
            try:
                path = jobs.pipeline.skeleton_video(jobs.task(tid), lambda: None)
            except ModelUnavailable as e:
                raise Problem(503, str(e)) from e
        return playback_file(path, path.with_suffix(".webm"), playback)

    @app.post(prefix + "/tasks/{tid}/cancel")
    def cancel(tid: str):
        jobs.cancel(tid)
        return task(tid)

    @app.post(prefix + "/tasks/{tid}/retry", status_code=202)
    def retry(tid: str):
        jobs.retry(tid)
        return {"task_id": tid}

    @app.delete(prefix + "/tasks/{tid}")
    def delete(tid: str):
        with skeleton_lock:
            jobs.delete(tid)
        return {"deleted": True}

    @app.get(prefix + "/assessments/{aid}")
    def report(aid: str, include_demonstration: bool = False):
        row = report_row(aid)
        path = jobs.pipeline.historical_report_path(row)
        if include_demonstration:
            data = json.loads(path.read_text(encoding="utf8"))
            ref = assessment_reference(row)
            meta = json.loads(ref["meta"]) if ref else {}
            demo = practice_demonstration(data, meta["action_id"]) if ref and ref["artifact"] else None
            data["demonstration"] = demo
            data["reference_name"] = meta.get("action_id")
            _, pairs = review_manifest(jobs, row, ref, data, demo)
            data["frame_pairs"] = [
                pair | {side: {k: pair[side][k] for k in ("frame", "time_ms", "angle_deg")}
                        for side in ("practice", "reference")} for pair in pairs
            ]
            if demo and demo["phase"] is not None:
                data["repeat_comparison"] = compare_repeat(data, demo)
                if ref["status"] in USABLE_REFERENCES:
                    prior = json.loads(jobs.task(row["task"])["payload"])["meta"]
                    data["repeat_settings"] = dict(
                        reference_id=row["ref"], version=row["version"], repeat_of=aid,
                        action_id=demo["action"] if demo["action"] in meta.get("phase_names", []) else prior["action_id"],
                        view=prior["view"], side=prior["side"])
            return JSONResponse(data)
        return Response(path.read_bytes(), media_type="application/json")

    @app.get(prefix + "/assessments/{aid}/frames/{index}/{side}.jpg", summary="查看对应原片上的关节角度")
    def comparison_still(aid: str, index: int, side: Literal["practice", "reference"]):
        row = report_row(aid)
        data = json.loads(jobs.pipeline.historical_report_path(row).read_text(encoding="utf8"))
        ref = assessment_reference(row)
        demo = practice_demonstration(data, json.loads(ref["meta"])["action_id"]) if ref else None
        folder, pairs = review_manifest(jobs, row, ref, data, demo)
        if not 0 <= index < len(pairs):
            raise Problem(404, "该段没有可对照的关键帧")
        path = folder / f"{index}-{side}.jpg"
        if not path.is_file():
            with still_locks[side]:
                render_stills(store, folder, pairs, row if side == "practice" else ref, side)
        return FileResponse(path, media_type="image/jpeg")

    @app.get(prefix + "/assessments/{aid}/media")
    def media(aid: str):
        row = report_row(aid)
        base = f"{prefix}/assessments/{aid}"
        data = json.loads(
            jobs.pipeline.historical_report_path(row).read_text(encoding="utf8")
        )
        return dict(
            annotated=base + "/annotated" if data["annotated_media_id"] else None,
            export_status=data.get("export_status"), export_error=data.get("export_error"),
            original=base + "/original",
            reference=base + "/reference",
            reference_segment=data["reference_segment"],
            practice_segment=data.get("practice_segment"),
            reference_offset_ms=data["reference_offset_ms"],
            segments=[
                {k: e[k] for k in ("start_ms", "end_ms", "reference_start_ms", "reference_end_ms")}
                for e in data["events"]
            ],
        )

    @app.get(prefix + "/assessments/{aid}/annotated")
    def annotated(aid: str, playback: Literal["webm"] | None = None):
        row = report_row(aid)
        if not Path(row["report"]).is_file():
            raise Problem(404, "标注导出失败，可重试任务")
        path = Path(row["report"])
        return playback_file(path, path.with_suffix(".webm"), playback)

    @app.get(prefix + "/assessments/{aid}/original")
    def practice_media(aid: str, playback: Literal["webm"] | None = None,
                       phase: int | None = Query(None, ge=1)):
        row = report_row(aid)
        if phase is None:
            return original(row["media"], playback)
        data = json.loads(jobs.pipeline.historical_report_path(row).read_text(encoding="utf8"))
        ref = assessment_reference(row)
        demo = practice_demonstration(data, json.loads(ref["meta"])["action_id"], phase)
        if not demo.get("practice_interval_ms"):
            raise Problem(404, "该阶段没有可对照的练习片段")
        return clip_interval(row, demo["practice_interval_ms"], playback)

    @app.get(prefix + "/assessments/{aid}/reference")
    def evidence(aid: str, playback: Literal["webm"] | None = None,
                 phase: int | None = Query(None, ge=1), paired: bool = False):
        row = report_row(aid)
        ref = assessment_reference(row)
        if not ref or not ref["artifact"]:
            raise Problem(404, "本次评分的参考版本不可用")
        if phase is not None:
            data = json.loads(jobs.pipeline.historical_report_path(row).read_text(encoding="utf8"))
            demo = practice_demonstration(data, json.loads(ref["meta"])["action_id"], phase)
            interval = demo["reference_interval_ms"] if paired else demo.get("phase_interval_ms", demo["reference_interval_ms"])
            if interval != data["reference_segment"]:
                return clip_interval(ref, interval, playback)
        return reviewed_clip(ref, playback)

    @app.get(prefix + "/configs")
    def configs():
        return store.rows("SELECT id,created,active FROM config ORDER BY created DESC")

    @app.get(prefix + "/configs/{cid}")
    def config(cid: str):
        row = store.one("SELECT data FROM config WHERE id=?", (cid,))
        if not row:
            raise Problem(404, "配置不存在")
        return json.loads(row["data"])

    @app.post(prefix + "/configs")
    def activate(cfg: Settings):
        try:
            return {"config_version": jobs.activate(cfg)}
        except (ValueError, RuntimeError) as e:
            raise Problem(422, str(e)) from e

    @app.post(prefix + "/configs/{cid}/rollback")
    def rollback(cid: str):
        return activate(Settings.model_validate(config(cid)))

    if ui:
        from .frontend import mount

        mount(app)
    return app
