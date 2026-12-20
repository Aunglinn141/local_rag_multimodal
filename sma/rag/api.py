import asyncio
import json
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..http_limits import UploadLimit
from ..storage import workspace_signature
from .agent import build_agent, score_text
from .contracts import ChatKey, Id, Question
from .conversation import ConversationMemory
from .course_reader import render_page
from .indexing import CaptionWorker
from .intent import only_similar_media
from .library import UploadTooLarge
from .qwen import ModelError, QwenVL
from .scoring import Scoring, ScoringError


def create_app(library, model=None, scoring=None):
    model = model or QwenVL()
    scoring = scoring or Scoring(library)
    agent = build_agent(library, model, scoring)
    memory = ConversationMemory(library)
    captions = CaptionWorker(library, model)
    web = Path(__file__).with_name("web")

    @asynccontextmanager
    async def lifespan(app):
        try:
            # Index before accepting questions, without consulting the scoring service.
            app.state.index_summary = library.sync()
            if library.text_library is not None:
                await asyncio.to_thread(library.text_library.query_vector, "太极拳")
            for skipped in app.state.index_summary["skipped"]:
                logging.getLogger(__name__).warning(
                    "跳过资料 %s：%s", skipped["name"], skipped["reason"]
                )
            if isinstance(model, QwenVL) and model.local_ollama:
                logger = logging.getLogger("uvicorn.error")
                logger.info("正在预热本机模型 %s。", model.model)
                try:
                    await asyncio.to_thread(model.warm_up)
                except ModelError as exc:
                    logger.warning(
                        "本机模型 %s 预热未完成，服务继续启动。%s", model.model, exc
                    )
                else:
                    logger.info("本机模型 %s 已预热并设置为常驻。", model.model)
            captions.start()
            yield
        finally:
            captions.close()
            model.client.close()
            scoring.client.close()

    app = FastAPI(title="太极多模态问答", version="1.0", lifespan=lifespan)
    app.add_middleware(
        UploadLimit,
        limit=lambda: max(library.upload_limits.values()) + 1024**2,
        detail="上传请求超过文件大小上限",
    )

    @app.middleware("http")
    async def local_requests(request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method in {"POST", "DELETE"}
            and origin
            and origin.rstrip("/") != str(request.base_url).rstrip("/")
        ):
            return JSONResponse({"detail": "来源不匹配"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(ScoringError)
    async def score_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": str(exc.args[0])}, status_code=404)

    @app.get("/", include_in_schema=False)
    def studio():
        return FileResponse(web / "index.html")

    @app.get("/api/rag/health", include_in_schema=False)
    def health():
        signature = workspace_signature(library.root, True, library.corpus, library.course_path,
                                        library.text_library.path if library.text_library else None)
        return Response(headers={"X-SMA-Workspace": signature})

    @app.get("/api/rag/status")
    def status():
        return dict(
            model=model.model,
            library=library.counts(),
            index=app.state.index_summary,
            vectors=dict(media=library.media_vectors.status(),
                         text=library.text_library.vector_status() if library.text_library else None),
            retrieval={"graph": {"enabled": library.graph_enabled, **library.course_graph.status()},
                       "reranker": library.reranker.status()},
            captions=captions.status(),
            upload_limits=library.upload_limits,
            scoring_url=scoring.base + "/ui/",
        )

    @app.post("/api/rag/library/captions", status_code=202)
    def resume_captions():
        captions.wake.set()
        return {"scheduled": True}

    @app.post("/api/rag/media", status_code=201)
    def upload(
        file: UploadFile = File(),
        purpose: Literal["library", "practice"] = Form(),
    ):
        try:
            item = library.upload(file.file, file.filename, purpose)
            if purpose == "library":
                captions.wake.set()
            return item
        except UploadTooLarge as exc:
            raise HTTPException(413, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/rag/sources/{media_id}/{frame}")
    def picture(media_id: Id, frame: int):
        return Response(library.picture(media_id, frame), media_type="image/jpeg")

    @app.get("/api/rag/videos/{media_id}")
    def public_video(media_id: Id):
        path, _ = library.public_video(media_id)
        return FileResponse(path)

    @app.get("/api/rag/text/{chunk_id}", response_class=PlainTextResponse)
    def text_passage(chunk_id: str):
        if library.text_library is None:
            raise KeyError("未配置文本知识库")
        passage = library.text_library.detail(chunk_id)
        return f"{passage.name}\n\n{passage.excerpt}"

    @app.get("/api/rag/courses/{course_id}/pages/{page}", response_class=HTMLResponse)
    def course_page(course_id: Id, page: int):
        return render_page(*library.courseware.detail(course_id, page))

    @app.get("/api/rag/course-media/{media_id}")
    def course_media(media_id: Id):
        content, mime = library.courseware.media(media_id)
        return Response(content, media_type=mime)

    @app.get("/api/rag/course-media/{media_id}/preview")
    def course_thumbnail(media_id: Id):
        content, mime = library.courseware.media(media_id, thumbnail=True)
        return Response(content, media_type=mime)

    @app.get("/api/rag/practices/{practice_id}/preview")
    def practice_preview(practice_id: Id):
        library.practice(practice_id)
        return Response(
            library.picture(practice_id, 0, library_only=False), media_type="image/jpeg"
        )

    @app.get("/api/rag/library")
    def browse(
        kind: Literal["page", "image", "video"] | None = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(12, ge=1, le=48),
    ):
        items = []
        if kind in {None, "page"}:
            items = [p.public() for p in library.courseware.pages(limit=limit, offset=offset)]
            if kind == "page" or len(items) == limit:
                return items
            pages = library.rows("SELECT count(*) FROM course_page")[0][0]
            offset, limit = max(0, offset - pages), limit - len(items)
        rows = library.rows(
            """SELECT id,name,kind,scope FROM asset WHERE scope IN ('corpus','library') AND (? IS NULL OR kind=?)
               ORDER BY scope DESC, CASE WHEN scope='library' THEN rowid END DESC, name COLLATE NOCASE
               LIMIT ? OFFSET ?""",
            (kind, kind, limit, offset),
        )
        return items + [
            dict(row) | {"preview": f"/api/rag/sources/{row['id']}/0"} for row in rows
        ]

    @app.get("/api/rag/references")
    def references():
        return scoring.references()

    @app.get("/api/rag/tasks/{task_id}")
    def poll(task_id: Id):
        return scoring.poll(task_id)

    @app.get("/api/rag/assessments/{aid}/practice")
    def assessment_practice(aid: Id):
        assessment = scoring.assessment(aid)
        return dict(answer=score_text(assessment), assessment=assessment, sources=[])

    def answer_payload(state):
        result = dict(
            answer=state["answer"],
            tools=state["tools"],
            model=model.model,
            model_error=state.get("model_error") or None,
            assessment=state.get("score"),
            sources=[s.public() for s in state.get("sources", [])],
        )
        if "attachment_query" in state and state.get("visual"):
            result["observation"] = state["visual"][:550]
        asset = state.get("asset") or {}
        if state["request"].conversation_id and asset.get("id"):
            comparison = state["request"].comparison
            result["attachment"] = dict(id=asset["id"], name=asset["name"], kind=asset["kind"],
                                        scope="practice" if asset["scope"] == "practice" else "library",
                                        comparison=comparison.model_dump(exclude_none=True) if comparison else None)
        return result

    @app.delete("/api/rag/conversations/{chat}")
    def forget_conversation(chat: ChatKey):
        memory.forget(chat)
        return {"deleted": True}

    @app.post("/api/rag/ask")
    def ask(request: Question):
        request, handle, prior_visual = memory.begin(request)
        result = answer_payload(agent.invoke(dict(request=request, tools=[], prior_visual=prior_visual), {"recursion_limit": 12}))
        memory.remember(handle, result=result, observation=result.get("observation"))
        return result

    @app.post("/api/rag/ask/stream")
    async def ask_stream(request: Question):
        request, handle, prior_visual = await asyncio.to_thread(memory.begin, request)
        def line(event):
            return json.dumps(event, ensure_ascii=False) + "\n"

        async def events():
            started = previous = perf_counter()
            first = None
            durations = {}
            state = {"request": request, "tools": [], "prior_visual": prior_visual}
            try:
                async for updates in agent.astream(state.copy(), {"recursion_limit": 12}, stream_mode="updates"):
                    for node, update in updates.items():
                        now = perf_counter()
                        durations[node] = durations.get(node, 0) + round((now - previous) * 1000)
                        previous = now
                        if not update:
                            continue
                        state.update(update)
                        if node == "score_tool" and (score := update.get("score", {})).get("assessment_id"):
                            first = round((now - started) * 1000)
                            if handle:
                                await asyncio.to_thread(memory.remember, handle, report=score["assessment_id"])
                            yield line({"type": "assessment_ready", "assessment": score,
                                        "answer": score_text(score), "elapsed_ms": first})
                        if node == "retrieve" and (score := update.get("score")) and (score.get("demonstration") or {}).get("teaching_tip"):
                            yield line({"type": "practice_tip", "assessment": score, "answer": score_text(score)})
                        if (node == "inspect" and "attachment_query" in update and update.get("visual")
                                and not only_similar_media(request.question)):
                            first = round((now - started) * 1000)
                            if handle:
                                await asyncio.to_thread(memory.remember, handle, observation=update["visual"])
                            yield line({"type": "observation", "text": update["visual"], "elapsed_ms": first})
                total = round((perf_counter() - started) * 1000)
                timings = {"first_answer": total if first is None else first, "total": total, "nodes": durations}
                result = answer_payload(state)
                if handle:
                    await asyncio.to_thread(memory.remember, handle, result=result, observation=result.get("observation"))
                yield line({"type": "result", "result": {**result, "timings_ms": timings}})
            except (ScoringError, KeyError) as exc:
                yield line({"type": "error", "detail": str(exc.args[0])})
            except Exception:
                logging.getLogger(__name__).exception("流式问答中断")
                yield line({"type": "error", "detail": "本次回答中断，可以重试。"})

        return StreamingResponse(events(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})

    app.mount("/assets", StaticFiles(directory=web), name="assets")
    return app
