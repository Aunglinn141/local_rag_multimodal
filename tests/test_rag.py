"""Run with the separate RAG interpreter to exercise both HTTP contracts and LangGraph."""

import asyncio
import base64
import io
import json
import sqlite3
import time
import threading
from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

pytest.importorskip("langgraph.graph")
from sma.api import create_app as scoring_app
from sma.rag.agent import score_text
from sma.rag.api import create_app
from sma.rag.attachment import evidence_sentences, match_attachment
from sma.rag.config import COURSE_FILE, KNOWLEDGE_ROOT
from sma.rag.contracts import PracticeFeedback, SupportedSentences, TeachingTip
from sma.rag.courseware import CoursePage
from sma.rag.feedback import checked_summary, feedback_evidence
from sma.rag.intent import requests_assessment
from sma.rag.knowledge_answer import Review, write_knowledge_answer
from sma.rag.library import Library, UploadTooLarge
from sma.rag.qwen import ModelOutputError, QwenVL
from sma.rag.scoring import Scoring, ScoringError, expert_feedback
from sma.rag.text_library import TextLibrary, TextPassage
from sma.rag import vector_index


def test_direct_embedding_without_a_keyword_hit_is_calibrated_and_reused(work, text_export, monkeypatch):
    path, vectors = text_export
    text = TextLibrary(path, work / "index.sqlite")
    text.sync()
    calls = []
    def encode(backend, words):
        calls.append((backend, words))
        return np.stack([vectors[0] if w.startswith("Slow") else vectors[1] for w in words])
    monkeypatch.setattr(text, "_encode", encode)
    assert text.search("quux", 1)[0].id == "def"
    assert text.search("quux", 1)[0].id == "def"
    assert len(calls) == 1 and text.vector_status()["alignment_cosine"] == 1
    assert text.vector_status()["alignment_input"] == "excerpt"
    reopened = TextLibrary(path, text.index)
    reopened.sync()
    monkeypatch.setattr(reopened, "_encode", lambda _, words: np.stack([vectors[0]] * len(words)))
    assert reopened.search("quux", 1) == []
    assert reopened.vector_status()["lexical_feedback"] and reopened.encoder_backend is None


@pytest.mark.parametrize("mixed_formats", [False, True])
def test_bge_calibrates_document_context_and_keeps_the_question_plain(work, text_export, monkeypatch, mixed_formats):
    path, vectors = text_export
    query = "quux"
    encoded = {query: vectors[1]}
    with closing(sqlite3.connect(path)) as db, db:
        for i, (chunk, data) in enumerate(db.execute("SELECT id,data FROM chunks ORDER BY id").fetchall()):
            doc = json.loads(data)
            doc["section_path"] = ["动作分解", "步型"]
            db.execute("UPDATE chunks SET data=? WHERE id=?", (json.dumps(doc), chunk))
            context = f"{doc['title']}\n动作分解 > 步型\n{doc['text']}"
            encoded[doc["text"] if mixed_formats and i == 0 else context] = vectors[i]
    text = TextLibrary(path, work / "index.sqlite")
    text.sync()
    def encode(backend, inputs):
        assert inputs[-1] == query
        return np.stack([encoded.get(s, -vectors[0]) for s in inputs])
    monkeypatch.setattr(text, "_encode", encode)
    hits = text.search(query, 1)
    if mixed_formats:
        assert not hits and text.vector_status()["lexical_feedback"]
    else:
        assert hits[0].id == "def" and text.encoder_backend == "local"
        assert text.vector_status()["alignment_input"] == "title_section_excerpt"


def test_ordinary_question_compares_late_candidates_and_preserves_subject(work, monkeypatch):
    corpus = work / "media"
    corpus.mkdir()
    for i, color in enumerate(["red", "green", "purple", "yellow", "blue"]):
        (corpus / f"{i}.jpg").write_bytes(photo(color))
    monkeypatch.setenv("SMA_RAG_CLIP_WEIGHTS", str(work / "missing"))
    lib = Library(work / "data", corpus)
    image = Image.new("RGB", (160, 100), "red")
    image.paste("blue", (80, 0, 160, 100))
    raw = io.BytesIO()
    image.save(raw, format="PNG")
    calls = []
    def observe(question, pictures):
        assert len(pictures) == 1 and Image.open(io.BytesIO(pictures[0])).width == 160
        return {"description": "右边的人伸出手臂。", "visible_features": [], "search_terms": "抬臂", "subject_box": [500,0,1000,1000]}
    def shortlist(pictures):
        assert len(pictures) == 2 and Image.open(io.BytesIO(pictures[0])).width < 90
        calls.append("grid")
        return [5]
    def choose(payload, pictures):
        assert len(payload["candidates"]) == 1 and len(pictures) == 2
        assert Image.open(io.BytesIO(pictures[0])).getpixel((40, 50))[2] > 200
        calls.append("verify")
        return 1
    model = fake_qwen([], observe=observe, shortlist=shortlist, match=choose)
    with TestClient(create_app(lib, model)) as client:
        item = upload(client, "people.png", raw.getvalue(), "practice")
        result = client.post("/api/rag/ask/stream", json={"practice_id": item["id"], "question":"右边那个人在做什么？"})
        events = [json.loads(s) for s in result.iter_lines()]
        assert [e["type"] for e in events] == ["observation", "result"]
        assert events[0]["text"] == "右边的人伸出手臂。"
        answer = events[1]["result"]
        assert answer["tools"] == ["inspect", "retrieve"] and answer["sources"]
        assert answer["timings_ms"]["first_answer"] <= answer["timings_ms"]["total"]
        assert "retrieve" in answer["timings_ms"]["nodes"] and calls == ["grid", "verify"]
        bad = client.post("/api/rag/ask/stream", json={"practice_id": "f"*32, "question": "图里的人在做什么？"})
        assert json.loads(bad.text)["type"] == "error"


def test_old_video_indexes_gain_temporal_coverage_without_renumbering_sources(work, monkeypatch):
    from sma.rag import media
    corpus = work / "videos"
    corpus.mkdir()
    path = corpus / "form.mp4"
    path.write_bytes(b"fixture")
    monkeypatch.setenv("SMA_RAG_CLIP_WEIGHTS", str(work / "missing"))
    monkeypatch.setattr(media, "run_media", lambda _: b'{"format":{"duration":60},"streams":[{"width":128,"height":96}]}')
    def still(_, ms):
        image = Image.new("RGB", (128, 96))
        image.paste("white", (ms//1000, 0, ms//1000+12, 90))
        return image
    monkeypatch.setattr(media, "video_still", still)
    lib = Library(work / "data", corpus)
    lib.sync()
    key = lib.rows("SELECT id FROM asset")[0][0]
    original = [(r["ms"],r["jpeg"]) for r in lib.frames(key, overview=True)]
    with closing(lib.connect()) as db, db:
        db.execute("DELETE FROM video_sampling")
        db.execute("DELETE FROM frame WHERE n>=4")
        db.execute("UPDATE frame SET caption='preserved' WHERE n=3")
    lib.sync()
    frames = lib.frames(key)
    assert [r["ms"] for r in frames[:4]] == [0,15000,30000,45000]
    assert [(r["ms"],r["jpeg"]) for r in frames[:4]] == original
    assert len(frames) > 4 and max(r["ms"] for r in frames) > 50000
    assert lib.rows("SELECT caption FROM frame WHERE n=3")[0][0] == "preserved"
    lib.sync()
    assert len(lib.frames(key)) == len(frames)


def test_public_video_opens_at_verified_times_and_practice_stays_private(work, video, monkeypatch):
    corpus = work / "library"
    corpus.mkdir()
    monkeypatch.setenv("SMA_RAG_CLIP_WEIGHTS", str(work / "missing"))
    library = Library(work / "rag", corpus)
    with TestClient(create_app(library, fake_qwen([]))) as client:
        data = video.read_bytes()
        original = upload(client, "demo.mp4", data, "library")
        practice = upload(client, "student.mp4", data, "practice")
        source = library.search("找动作相近的视频", practice["id"], limit=1)[0]
        neighbors = library.video_neighbors(source)
        times = [source.ms, *(t for t, _ in neighbors)]
        link = replace(source, interval_ms=(min(times), max(times))).public()["url"]
        assert neighbors and link.startswith(f"/api/rag/videos/{original['id']}#t=")
        media = client.get(link.split("#")[0], headers={"Range": "bytes=0-31"})
        assert media.status_code == 206 and media.content == data[:32]
        assert client.get(f"/api/rag/videos/{practice['id']}").status_code == 404


def test_stream_delivers_the_observation_while_retrieval_is_waiting(work, monkeypatch):
    corpus = work / "corpus"
    corpus.mkdir()
    library = Library(work / "stream", corpus)
    item = library.upload(io.BytesIO(photo("blue")), "practice.jpg", "practice")
    model = fake_qwen([])
    scoring = Scoring(library)
    app = create_app(library, model, scoring)
    observed = threading.Event()
    def search(*args, **kwargs):
        assert observed.wait(timeout=4), "retrieval finished before the first response body could reach the client"
        return []
    monkeypatch.setattr(library, "search", search)
    body = json.dumps({"practice_id": item["id"], "question": "这张照片里的人在做什么？"}).encode()
    events = []
    async def play():
        requested = False
        async def receive():
            nonlocal requested
            if not requested:
                requested = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.Event().wait()
        async def send(message):
            for line in message.get("body", b"").splitlines():
                event = json.loads(line)
                events.append(event["type"])
                if event["type"] == "observation":
                    observed.set()
        scope = {"type":"http", "asgi":{"version":"3.0"}, "http_version":"1.1", "scheme":"http",
                 "server":("test",80), "client":("test",1), "method":"POST", "path":"/api/rag/ask/stream",
                 "query_string":b"", "root_path":"", "headers":[(b"content-type",b"application/json")]}
        await asyncio.wait_for(app(scope, receive, send), timeout=8)
    try:
        asyncio.run(play())
        assert events == ["observation", "result"]
    finally:
        model.client.close()
        scoring.client.close()


@pytest.fixture
def text_export(work):
    path = work / "bge-m3.sqlite3"
    first = "Slow shifts of body weight were observed in the balance study."
    second = "云手练习时可以观察抬起手臂的姿态。"
    vectors = np.eye(2, 1024, dtype="<f4")
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE, data TEXT);
            CREATE TABLE vectors(chunk INTEGER, excerpt TEXT, vector BLOB);
            CREATE TABLE progress(state TEXT);
        """)
        db.execute("INSERT INTO progress VALUES(?)", (json.dumps({"config": {"model": "BAAI/bge-m3"}}),))
        for i, (key, title, excerpt) in enumerate([("abc", "Balance study", first), ("def", "云手观察", second)]):
            data = json.dumps(dict(title=title, page_start=i+8, page_end=i+8, text=excerpt))
            db.execute("INSERT INTO chunks VALUES(?,?,?)", (i+10, key, data))
            db.execute("INSERT INTO vectors VALUES(?,?,?)", (i+10, excerpt, vectors[i].tobytes()))
        db.execute("INSERT INTO vectors VALUES(?,?,?)", (10, first, vectors[0].tobytes()))
    return path, vectors


def test_faiss_text_cache_preserves_export_rowids_and_recovers(work, text_export, monkeypatch):
    path, vectors = text_export
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE vectors SET rowid=937 WHERE rowid=2")
    store = work / "索引.sqlite"
    text = TextLibrary(path, store)
    text.sync()
    assert text.nearest(vectors[1], 12) == [937]
    assert text.vector_status()["faiss_vectors"] == 3
    native = store.with_suffix(".faiss")
    stamp = native.stat().st_mtime_ns
    reopened = TextLibrary(path, store)
    with monkeypatch.context() as patch:
        patch.setattr(vector_index, "unit_rows", lambda *_: pytest.fail("FAISS cache was rebuilt"))
        reopened.sync()
    assert native.stat().st_mtime_ns == stamp
    reopened.encoder_state = "unavailable"
    monkeypatch.setattr(reopened, "query_vector", lambda *_: None)
    assert [hit.id for hit in reopened.search("云手", 8)] == ["def"]
    native.write_bytes(b"interrupted cache")
    recovered = TextLibrary(path, store)
    recovered.sync()
    assert recovered.nearest(vectors[1], 10) == [937]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM vectors WHERE rowid=937")
    recovered.sync()
    assert recovered.nearest(vectors[1], 10) == []


def test_media_faiss_matches_text_and_pixels_to_public_video_timestamps(work):
    folder = work / "media"
    folder.mkdir()
    for name, color in [("a.jpg", "green"), ("b.jpg", "blue")]:
        (folder / name).write_bytes(photo(color))
    library = Library(work / "rag", folder)
    encoded = []

    class Encoder:
        def images(self, pictures):
            encoded.extend(pictures)
            return np.stack([np.asarray(Image.open(io.BytesIO(p)), dtype=np.float32)[0, 0] for p in pictures])

        def text(self, query):
            assert query == "a person raising both arms"
            return [[0, 0, 1]]

    media = library.media_vectors
    media.encoder_checked, media.encoder_id, media.encoder = True, "test-clip", Encoder()
    library.sync()
    public = {row["name"]:row["id"] for row in library.rows("SELECT id,name FROM asset")}
    with closing(library.connect()) as db, db:
        db.execute("INSERT INTO asset VALUES('film','library','c.mp4','video','v1','.mp4')")
        for n, name in enumerate(["a.jpg", "b.jpg"]):
            db.execute("""INSERT INTO frame(asset,n,ms,jpeg,visual)
                SELECT 'film',?,?,jpeg,visual FROM frame WHERE asset=?""", (n, 1750 * n, public[name]))
    private = library.upload(io.BytesIO(photo("blue")), "query.jpg", "practice")
    words = "a person raising both arms"
    hit = library.search("帮我找一段视频", expansion=words)[0]
    assert (hit.id, hit.frame, hit.ms) == ("film", 1, 1750)
    assert library.search("找动作相似的照片", private["id"])[0].id == public["b.jpg"]
    assert library.search("找一张照片", expansion=words)[0].id == public["b.jpg"]
    assert library.search("找视频", public["b.jpg"])[0].ms == 1750
    assert isinstance(media.index.native, vector_index.faiss.IndexFlatIP)
    assert len(encoded) == 5  # Four reference frames plus the private query, exactly once.
    assert not library.rows("SELECT 1 FROM frame_embedding WHERE asset=?", (private["id"],))
    with closing(library.connect()) as db, db:
        db.execute("UPDATE frame SET relevant=0 WHERE asset=?", (public["b.jpg"],))
    assert [s.id for s in library.search("找一张照片", expansion=words)] == [public["a.jpg"]]
    assert media.status()["frames"] == 3 and len(encoded) == 5


@pytest.mark.parametrize("valid_shortlist", [True, False])
def test_image_search_shortlists_all_frames_then_checks_original_pixels(work, monkeypatch, valid_shortlist):
    folder = work / "media"
    folder.mkdir()
    for i, color in enumerate(["green", "blue", "red", "yellow", "purple"]):
        (folder / f"{i}.jpg").write_bytes(photo(color))
    monkeypatch.setenv("SMA_RAG_CLIP_WEIGHTS", str(work / "absent"))
    library = Library(work / "rag", folder)
    batches = []
    overviews = []

    def shortlist(pictures):
        assert pictures[0] == pixels and len(pictures) == 2
        sheet = Image.open(io.BytesIO(pictures[1]))
        width, height = sheet.width // 3, sheet.height // 2
        centers = [sheet.getpixel(((i % 3) * width + width // 2, (i // 3) * height + height // 2 + 14))
                   for i in range(5)]
        assert len(set(centers)) == 5
        blue = max(range(5), key=lambda i: centers[i][2] - centers[i][0] - centers[i][1])
        overviews.append(blue)
        return [blue + 1, 999, blue + 1] if valid_shortlist else [999]

    def choose(payload, pictures):
        assert all("file" not in r for r in payload["candidates"])
        assert pictures[0] == pixels and len(pictures) == 1 + len(payload["candidates"])
        batches.append(pictures[1:])
        selected = next((i for i, reference in enumerate(pictures[1:], 1) if reference == pixels), 0)
        return {"source": selected, "shared_pose": "两幅画面中的手臂都向前伸"}

    model = fake_qwen([], match=choose, shortlist=shortlist,
                      observe=lambda *_: pytest.fail("explicit image search ran a separate description"))
    with TestClient(create_app(library, model)) as client:
        item = upload(client, "input.jpg", photo("blue"), "practice")
        pixels = library.frames(item["id"])[0]["jpeg"]
        result = client.post("/api/rag/ask", json={"question":"找一张和这个动作最像的照片", "practice_id":item["id"]}).json()
        assert result["tools"] == ["retrieve", "inspect"] and not result["model_error"]
        assert len(overviews) == 1
        assert [len(group) for group in batches] == ([1] if valid_shortlist else [3, 2])
        assert result["answer"] == "两幅画面中的手臂都向前伸。"
        assert len(result["sources"]) == 1
        assert client.get(result["sources"][0]["preview"]).content == pixels


def test_text_library_chat_cites_database_passage_and_keeps_pdf_followup(work, text_export, monkeypatch):
    path, vectors = text_export
    corpus = work / "corpus"
    corpus.mkdir()
    source_bytes = path.read_bytes()
    library = Library(work / "rag", corpus, text_library=path)
    monkeypatch.setattr(TextLibrary, "query_vector", lambda *_: None)
    prompts = []
    with TestClient(create_app(library, fake_qwen([], prompts=prompts))) as client:
        assert client.get("/api/rag/status").json()["library"]["text"] == 2
        for question, expected in [("论文中怎样描述云手？", "def"), ("What does the balance paper say?", "abc")]:
            result = client.post("/api/rag/ask", json={"question": question}).json()
            assert result["tools"] == ["retrieve"] and not result["model_error"]
            assert [s["chunk_id"] for s in result["sources"]] == [expected]
            source = result["sources"][0]
            assert source["kind"] == "text" and "[1]" not in result["answer"]
            assert "文献，第" not in result["answer"] and "(paper," not in result["answer"]
            assert prompts[-1][1]["sources"][0]["text"] == source["caption"]
            reader = client.get(source["url"])
            assert reader.status_code == 200 and source["name"] in reader.text and source["caption"] in reader.text
        followup = {"question": "Tell me more", "history": [{"question": question, "answer": result["answer"]}]}
        assert client.post("/api/rag/ask", json=followup).json()["sources"][0]["chunk_id"] == "abc"
        related = client.post("/api/rag/ask", json={
            "question": "去文本知识库里查找相关的内容",
            "history": [{"question": "这是哪一式？", "answer": "这个姿势有些像云手。"}],
        }).json()
        assert related["tools"] == ["retrieve"] and related["sources"][0]["chunk_id"] == "def"
        assert prompts[-1][1]["sources"][0]["text"] == related["sources"][0]["caption"]
        assert client.get("/api/rag/text/missing").status_code == 404
        monkeypatch.setattr(TextLibrary, "query_vector", lambda *_: vectors[1])
        assert [s.id for s in library.search("unseen synonym")] == ["def"]
    assert path.read_bytes() == source_bytes


def test_wider_text_lookup_deduplicates_and_keeps_relevant_windows(work, text_export, monkeypatch):
    path, vectors = text_export
    corpus = work / "corpus"
    corpus.mkdir()
    with closing(sqlite3.connect(path)) as db, db:
        for i in range(9):
            # Two separately indexed chunks contain the same passage. The query is at the end.
            text = "课程的背景介绍。" * 100 + f"手挥琵琶，脚跟轻落。教学笔记 {min(i, 7)}。"
            data = json.dumps({"text": text, "title": f"练习笔记 {i}"})
            db.execute("INSERT INTO chunks VALUES(?,?,?)", (20 + i, f"lesson-{i}", data))
            db.execute("INSERT INTO vectors VALUES(?,?,?)", (20 + i, text, vectors[0].tobytes()))
    monkeypatch.setattr(TextLibrary, "query_vector", lambda *_: None)
    lib = Library(work / "rag", corpus, text_library=path)
    prompts = []
    with TestClient(create_app(lib, fake_qwen([], prompts=prompts))) as client:
        question = "请查文本知识库，手挥琵琶的脚跟怎么放？"
        result = client.post("/api/rag/ask", json={"question": question}).json()
        sources = result["sources"]
        assert result["tools"] == ["retrieve"] and not result["model_error"]
        assert len(sources) == len({s["caption"] for s in sources}) == 8
        assert len(lib.search("手挥琵琶")) == 8
        records = prompts[-1][1]["sources"]
        assert len(records) == 8 and sum(len(r["text"]) for r in records) <= 3600
        for record, source in zip(records, sources, strict=True):
            assert "脚跟轻落" in record["text"] and record["text"] in source["caption"]
        history = [{"question": question, "answer": result["answer"],
                    "sources": [{"kind": s["kind"], "title": s["title"]} for s in sources]}]
        assert client.post("/api/rag/ask", json={"question": "你好", "history": history}).is_success


def test_text_answer_fills_an_unanswered_part_without_repeating_accepted_parts():
    passages = [
        TextPassage("hands", "合手", 10, 10, "两手在身前合起，肘关节稍微弯曲。"),
        TextPassage("feet", "脚步", 11, 11, "前脚以脚跟轻触地面，后腿承担重心。"),
    ]
    attempts = []

    class Writer:
        def chat(self, system, prompt, pictures, *, output, max_tokens):
            data = json.loads(prompt)
            if output is Review:
                return output(supported=[p["id"] for p in data["paragraphs"]])
            attempts.append(data["writing_request"])
            if len(attempts) == 1:
                return output(paragraphs=[
                    {"sources": [1], "text": "手在胸前合拢。"},
                    {"sources": [2], "text": "重心前移，同时重心回坐。"},
                ])
            return output(paragraphs=[{"sources": [2], "text": "前脚跟点地，重量留在后腿。"}])

    answer = write_knowledge_answer(Writer(), None, passages, "双手、脚步和重心怎样配合？", "")
    assert len(attempts) == 2 and "只补充步型、重心" in attempts[1]
    assert answer.count("手在胸前合拢") == 1 and "重量留在后腿" in answer and "同时重心回坐" not in answer


def test_missing_parts_use_original_citations_after_a_focused_rewrite():
    passages = [TextPassage(str(i), title, i, i, text) for i, (title, text) in enumerate([
        ("合手", "双掌在胸前靠拢，保持自然。"), ("落脚", "左脚跟轻轻触地。"), ("虚实", "重量留在右腿。")], 1)]

    class Writer:
        def chat(self, _, prompt, pictures, *, output, max_tokens):
            data = json.loads(prompt)
            if output is Review:
                return output(supported=[1])
            part = data.get("requested_detail")
            if part:
                assert len(data["sources"]) == 1 and data["sources"][0]["id"] == 1
            text = {"步型": "左脚用脚跟点一下地。", "重心": "右腿承重。"}.get(part, "把两手收向身前。")
            return output(paragraphs=[{"sources": [1], "text": text}])

    answer = write_knowledge_answer(Writer(), None, passages, "双手、脚步和重心怎么配合？请附出处。", "")
    assert "左脚用脚跟点一下地。（文献，第 2 页）[2]" in answer
    assert "右腿承重。（文献，第 3 页）[3]" in answer


def test_supplied_course_is_retrieved_as_knowledge_with_verifiable_page_citations(work):
    deck = KNOWLEDGE_ROOT / COURSE_FILE
    if not deck.is_file():
        pytest.skip("本地教学课件未安装")
    corpus = work / "corpus"
    corpus.mkdir()
    library = Library(work / "rag", corpus, deck)
    prompts = []
    with TestClient(create_app(library, fake_qwen([], prompts=prompts))) as client:
        assert client.get("/api/rag/status").json()["library"] == {"page": 59}
        assert library.rows("SELECT count(*) FROM course_media")[0][0] == 199
        result = client.post("/api/rag/ask", json={"question": "右蹬脚时脚尖怎么放，双手如何配合？请附上出处。"}).json()
        page = result["sources"][0]
        assert page["page"] == 30 and page["heading"] == "十三：右蹬脚"
        assert result["assessment"] is None and result["tools"] == ["retrieve"]
        assert "[1]" in result["answer"] and "[4]" not in result["answer"] and "[9999]" not in result["answer"]
        assert "分手撑掌与蹬脚同时完成" in prompts[-1][1]["sources"][0]["text"]
        reader = client.get(page["url"])
        assert "脚尖上勾" in reader.text and "image124.GIF" in reader.text
        assert client.get(page["preview"]).headers["content-type"] == "image/jpeg"
        text_page = client.get("/api/rag/library?kind=page&offset=52&limit=1").json()[0]
        assert text_page["page"] == 53 and text_page["preview"] is None
        assert "徐徐吞吐" in client.get(text_page["url"]).text
        assert {p.page for p in library.search("第九式单鞭")} == {22, 23}
        assert [p.page for p in library.search("第29到30页")] == [29, 30]
        assert {p.page for p in library.search("云手的口令")} == {56}
        assert {p.page for p in library.search("太极拳有哪些注意事项？")} == {50, 51, 52, 53}
        assert library.search("练太极拳时怎么呼吸？")[0].page == 53
        assert library.search("野马分鬃的学练要点")[0].page == 7
        general = client.post("/api/rag/ask", json={"question": "请问右蹬脚的正确姿势是什么？"}).json()
        assert general["assessment"] is None and general["sources"][0]["heading"] == "十三：右蹬脚"
    with TestClient(create_app(library, fake_qwen([], offline=True))) as client:
        result = client.post("/api/rag/ask", json={"question": "云手的学练要点是什么？"}).json()
        assert result["sources"][0]["page"] == 26 and result["assessment"] is None
        assert result["model_error"] and "转腰带手交叉划圆" not in result["answer"]
        assert "转腰带手交叉划圆" in result["sources"][0]["caption"]


def test_explaining_a_quoted_tip_and_followups_uses_the_same_form_and_never_scores(
    work,
):
    deck = KNOWLEDGE_ROOT / COURSE_FILE
    if not deck.is_file():
        pytest.skip("本地教学课件未安装")
    corpus = work / "corpus"
    corpus.mkdir()
    library = Library(work / "rag", corpus, deck)
    quote = (
        "学练要点　弓步时，不可将重心过早前移，造成脚掌沉猛落地，后脚应有蹬碾动作。 "
        "分手与弓步要协调同步。（第 7 页）[1]"
    )
    history = [{"question": "课件的学练要点是什么？", "answer": quote}]
    plain_history = [{"question": "练习要注意什么？", "answer": "前脚轻落，两手分开。",
                      "sources": [{"kind": "page", "page": 7}]}]
    prompts = []
    with TestClient(create_app(library, fake_qwen([], prompts=prompts))) as client:
        for question, turns in [
            (quote + " 我感觉可以回答的更详细一些", []),
            ("我感觉可以回答的更详细一些", history),
            ("这是在做什么？", history),
            ("换一种说法", history),
            ("讲详细一点", plain_history),
            ("第7页，请不要逐字照抄，用自己的话详细说明", []),
        ]:
            prompts.clear()
            response = client.post(
                "/api/rag/ask", json={"question": question, "history": turns}
            )
            response.raise_for_status()
            result = response.json()
            assert [s["page"] for s in result["sources"]] == [7, 6]
            assert result["tools"] == ["retrieve"] and result["assessment"] is None
            answer = result["answer"]
            assert answer == (
                "左野马分鬃由身前的抱球姿势展开，左脚往左前迈时两手向前后打开。\n\n"
                "迈步时留意重心，前脚轻轻落下，后脚配合着蹬地碾转。再看弓步到位时两手是否也刚好分开。"
            )
            assert result["model_error"] is None
            written = next(v for kind, v in prompts if kind == "answer" and "sources" in v)
            assert "不可将重心过早前移" in written["sources"][0]["text"]
            assert "左脚向左前方迈出一步" in written["sources"][1]["text"]
            assert written["question"] == question
        vague = client.post("/api/rag/ask", json={"question": "这是在做什么？"}).json()
        assert (
            not vague["tools"]
            and not vague["sources"]
            and "哪一个动作" in vague["answer"]
        )
        exact = client.post(
            "/api/rag/ask", json={"question": "贴出第 6 页完整原文"}
        ).json()
        assert [s["page"] for s in exact["sources"]] == [6]
        assert exact["sources"][0]["caption"] in exact["answer"]
        assert [p.page for p in library.search("只用第 7 页详细解释")] == [7]
    with TestClient(create_app(library, fake_qwen([], offline=True))) as client:
        offline = client.post(
            "/api/rag/ask", json={"question": quote + " 请详细解释"}
        ).json()
        assert offline["model_error"] and "重心过早前移" not in offline["answer"]
        assert [s["page"] for s in offline["sources"]] == [7, 6]


def test_rewrite_retries_on_copy_bad_refs_and_unsupported_claims_and_uses_new_source():
    original = "脚尖上勾，方向为右前方约 30 度。分手撑掌与蹬脚同时完成。"
    page = CoursePage("course", "课件", "test.pptx", 4, "十三：右蹬脚", original, None, None)
    wording = "可以慢放看一看，双掌撑开和右脚蹬出是不是同时到位。"

    class Writer:
        def __init__(self, raw, prose):
            self.raw = raw
            self.prose = prose
            self.attempts = 0

        def chat(self, _, prompt, pictures, *, output, max_tokens):
            data = json.loads(prompt)
            assert data["sources"][0]["text"] == self.raw
            if output is Review:
                assert [p["text"] for p in data["paragraphs"]] == [self.prose]
                return output(supported=[1])
            self.attempts += 1
            if "revision" not in data:
                return output(paragraphs=[
                    {"sources": [1], "text": self.raw},
                    {"sources": [1], "text": "把脚尖上勾到 30 度。"},
                    {"sources": [7], "text": "掌应先放开。"},
                ])
            return output(paragraphs=[{"sources": [1], "text": self.prose}])

    writer = Writer(original, wording)
    assert write_knowledge_answer(writer, None, [page], "蹬脚和分手怎样配合？", "") == wording
    assert writer.attempts == 2
    revised = replace(page, body="按掌时轻轻屈肘，手臂保持放松。")
    new_prose = "掌向下按的时候，让胳膊弯一点，留意手臂是否放松。"
    writer = Writer(revised.body, new_prose)
    assert write_knowledge_answer(writer, None, [revised], "手臂怎么办？请给出页码。", "") == new_prose + "（第 4 页）[1]"


def test_unverified_rewrite_never_falls_back_to_source_text():
    page = CoursePage("course", "课件", "test.pptx", 4, "十三：右蹬脚",
                      "学练要点：分手撑掌与蹬脚同时完成。", None, None)
    class Unsupported:
        def chat(self, _, prompt, pictures, *, output, max_tokens):
            if output is Review:
                return output(supported=[])
            return output(paragraphs=[{"sources": [1], "text": "要先把两只手分开，等站稳以后才伸腿。"}])

    with pytest.raises(ModelOutputError, match="核实"):
        write_knowledge_answer(Unsupported(), None, [page], "手脚怎样配合？", "")


def test_plain_reply_rewrites_source_commentary_before_display():
    page = CoursePage("course", "课程", "lesson.pptx", 4, "五：手挥琵琶", "右臂稍向前伸展。", None, None)

    class Writer:
        attempts = 0

        def chat(self, _, prompt, pictures, *, output, max_tokens):
            if output is Review:
                return output(supported=[1])
            self.attempts += 1
            body = "右胳膊往前送一点。"
            if self.attempts == 1:
                body = "根据课件第 4 页，" + body
            return output(paragraphs=[{"sources": [1], "text": body}])

    writer = Writer()
    assert write_knowledge_answer(writer, None, [page], "胳膊怎么放？", "") == "右胳膊往前送一点。"
    assert writer.attempts == 2


def test_text_lookup_retries_with_a_short_grounded_answer():
    passage = TextPassage("step", "太极步型", 1, 1, "左脚跟贴在地面，右腿承受身体重心。")
    wording = "重量落在右腿上，左脚用脚跟轻轻点地。"

    class Writer:
        def chat(self, system, prompt, pictures, *, output, max_tokens):
            if output is Review:
                return output(supported=[1])
            assert json.loads(prompt)["sources"][0]["text"] == passage.excerpt
            body = wording if "挑最有帮助的一条事实" in system else passage.excerpt
            return output(paragraphs=[{"sources": [1], "text": body}])

    assert write_knowledge_answer(Writer(), None, [passage], "脚怎么放？", "") == wording


def test_teaching_passage_explains_the_form_without_identifying_the_person():
    passage = TextPassage("hands", "手挥琵琶", 1, 1, "左右两手在身体前侧合起。")

    class Writer:
        def chat(self, _, prompt, pictures, *, output, max_tokens):
            if output is Review:
                assert "这个人" not in json.loads(prompt)["paragraphs"][0]["text"]
                return output(supported=[1])
            return output(paragraphs=[{"sources": [1], "text": "这个人在做手挥琵琶。两手往身前合。"}])

    answer = write_knowledge_answer(Writer(), None, [passage], "手怎么放？", "手挥琵琶", brief=True)
    assert answer == "两手往身前合。"


def test_expert_rule_matches_reference_phase_and_rule(work):
    rule=dict(reference_id="routine",reference_version=2,action_id="云手",phase_id=2,
              rule_id="left_elbow/threshold-v1",approved=True,advice="在标记帧复核左肘投影角",source="测试标注")
    event=dict(action_id="云手",phase_id=2,rule_id=rule["rule_id"],start_ms=2000,reference_key_ms=2400)
    path=work/"rules.json"
    path.write_text(json.dumps([rule]),encoding="utf8")
    report=dict(reference_id="routine",reference_version=2,events=[event])
    assert expert_feedback(report,path)[0]["reference_key_ms"]==2400
    assert not expert_feedback(report|{"reference_version":1},path)
    assert not expert_feedback(report|{"events":[event|{"body_part":"flow"}]},path)


def photo(color):
    stream = io.BytesIO()
    Image.new("RGB", (180, 220), color).save(stream, "JPEG")
    return stream.getvalue()


def test_feedback_uses_only_this_reports_measurements_and_review_frames():
    report = {
        "status": "scored", "subscores": {"upper": 73.8, "lower": 99.5},
        "events": [{"start_ms": 1133, "end_ms": 4267, "reference_key_ms": 2530,
                    "body_part": "right_elbow", "metric": "right_elbow", "unit": "deg", "observed": 120.0,
                    "reference": 140.0, "feedback": "右肘角度低于参考范围"}],
    }
    facts, steps = feedback_evidence(report, "video")
    feedback = PracticeFeedback(summary=["先复查上肢。"], explanation=[2, 3, 99], suggestions=[99, 1, 1])
    answer = feedback.as_text(facts, steps)
    assert "上肢为 73.8 分" in answer and "持续约 3.13 秒" in answer
    assert "示范 2.53 秒" in answer and "右肩、右肘和右腕" in answer
    assert "右肘舒展一点" in answer
    assert answer.count("1. 慢放练习") == 1
    assert "Result interpretation" in feedback.as_text(*feedback_evidence(report, "video", True), english=True)


def test_checked_summary_excludes_unmeasured_numbers_and_unsupported_claims():
    supported = "这张照片可以用来核对这一帧里肘的位置。"
    unsupported = "右腿支撑力不足。"

    class Checker:
        def chat(self, system, prompt, *, output, max_tokens):
            candidates = json.loads(prompt)["candidates"]
            assert candidates == {"1": supported, "2": unsupported}
            assert output is SupportedSentences
            return output(supported=[1, 99])

    sentences = [supported, "标准肘角为 30°。", unsupported]
    facts, steps = feedback_evidence({"status": "static", "angles_deg": {"右肘": 136}}, "image")
    assert checked_summary(Checker(), sentences, "右肘 136°", facts, steps, compared=True) == [supported]


def test_video_without_reference_does_not_label_a_change_of_angle_abnormal():
    report = {"status": "needs_reference", "samples": [
        {"time_ms": 1000, "angles_deg": {"右膝": 153}},
        {"time_ms": 2000, "angles_deg": {"右膝": 104}},
    ]}
    facts, steps = feedback_evidence(report, "video")
    observation = "右膝在两个抽帧的角度分别为 153° 和 104°。"

    class Checker:
        def chat(self, system, prompt, *, output, max_tokens):
            assert json.loads(prompt)["candidates"] == {"1": observation}
            return output(supported=[1])

    sentences = [observation, "右膝由 153° 到 104°，角度变化异常。", "The knee angle is abnormally low."]
    assert checked_summary(Checker(), sentences, "", facts, steps, compared=False) == [facts[0], observation]


def fake_qwen(calls, offline=False, prompts=None, invalid_route=False, forced_action=None, observe=None, match=None, shared=None, shortlist=None):
    def completion(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"].startswith("qwen")
        system, user = body["messages"]
        content = user["content"]
        images = [part for part in content if part["type"] == "image_url"]
        assert all(
            p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in images
        )
        calls.append((system["content"], len(images)))
        if offline:
            message = f"model '{body['model']}' not found"
            return httpx.Response(
                404, json={"error": {"message": message, "type": "not_found_error"}}
            )
        if "caption" in system["content"]:
            answer = json.dumps({"caption": "练习者抬臂 raised arm", "relevant": True})
        elif "路由器" in system["content"]:
            state = json.loads(content[0]["text"])
            if prompts is not None:
                prompts.append(("route", state))
            # Intentionally try to finish early. Explicit form questions still require measurements.
            action = forced_action or ("retrieve" if not state["observations"]["tools"] else "finish")
            answer = "{}" if invalid_route else json.dumps({"action": action, "query": "raised arm"})
        elif "看用户这次指定的照片" in system["content"]:
            pixels = [base64.b64decode(part["image_url"]["url"].split(",", 1)[1]) for part in images]
            assert pixels
            response = observe(content[0]["text"], pixels) if observe else {
                "description": "图中人物把手臂向前抬起，身体保持直立。", "search_terms": "抬臂 raised arm"}
            response.setdefault("visible_features", [])
            response.setdefault("person_visible", True)
            answer = json.dumps(response, ensure_ascii=False)
        elif "候选拼图" in system["content"]:
            pixels = [base64.b64decode(part["image_url"]["url"].split(",", 1)[1]) for part in images]
            answer = json.dumps({"sources": shortlist(pixels) if shortlist else []})
        elif "为用户上传的画面匹配动作资料" in system["content"] or "为候选招式选教学段落" in system["content"]:
            payload = json.loads(content[0]["text"])
            pixels = [base64.b64decode(p["image_url"]["url"].split(",", 1)[1]) for p in images]
            selected = match(payload, pixels) if match else 0
            if payload["candidates"][0].get("kind") == "text":
                if isinstance(selected, list):
                    result = {"matches": selected}
                else:
                    result = {"matches": [{"source": selected, "sentence": 1}] if selected else []}
            else:
                result = selected if isinstance(selected, dict) else {"source": selected}
            answer = json.dumps(result)
        elif "为相近招式找一处" in system["content"]:
            assert images
            pairs = json.loads(content[0]["text"])
            if prompts is not None:
                prompts.append(("compare", pairs))
            selected = next((p["id"] for p in pairs if p["visible"] == "右臂前伸" and p["reference"] == "右臂略向前伸"), 0)
            answer = json.dumps({"source": selected if shared is None else shared})
        elif "观察用户" in system["content"]:
            assert images
            answer = "可观察本次画面中的手臂位置。"
        elif "核对知识库改写" in system["content"]:
            items = json.loads(content[0]["text"])["paragraphs"]
            answer = json.dumps({"supported": [p["id"] for p in items]})
        elif "太极知识库助手" in system["content"]:
            data = json.loads(content[0]["text"])
            if prompts is not None:
                prompts.append(("answer", data))
            pages = {r.get("page"): r["id"] for r in data["sources"]}
            if {6, 7} <= pages.keys():
                paragraphs = [
                    {"text": "左野马分鬃由身前的抱球姿势展开，左脚往左前迈时两手向前后打开。", "sources": [pages[6]]},
                    {"text": "迈步时留意重心，前脚轻轻落下，后脚配合着蹬地碾转。再看弓步到位时两手是否也刚好分开。", "sources": [pages[7]]},
                ]
            elif 30 in pages:
                paragraphs = [{"text": "右脚向前蹬时将脚尖勾起来，双掌也在这时向两旁撑开。", "sources": [pages[30]]}]
            elif 12 in pages:
                paragraphs = [{"text": "合手时，两个肘弯起来，双手收回身前。", "sources": [pages[12]]}]
            elif len(data["sources"]) == 1 and data["sources"][0].get("about_form"):
                paragraphs = [{"text": "做这一式时，身体往后坐，重量落到后腿上。", "sources": [1]}]
            else:
                prose = "With the arms raised, the body stays upright." if data["question"].isascii() else "手臂抬起，身体站直。"
                paragraphs = [{"text": prose, "sources": [1]}]
            answer = json.dumps({"paragraphs": paragraphs})
        elif "核对本次评分解读" in system["content"]:
            answer = json.dumps({"supported": [1]})
        else:
            if prompts is not None:
                prompts.append(("answer", json.loads(content[0]["text"])))
            answer = "可对照资料 [1] 中的姿态复核练习。"
            if "response_format" in body:
                answer = json.dumps({
                    "summary": ["这次测量可以用来对照同一阶段的姿态。"],
                    "explanation": [1, 2],
                    "suggestions": [1],
                })
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    return QwenVL(
        httpx.Client(
            base_url="http://qwen.test/v1/", transport=httpx.MockTransport(completion)
        )
    )


def wait_for(get, terminal):
    for _ in range(300):
        response = get()
        response.raise_for_status()
        value = response.json()
        if terminal(value):
            return value
        time.sleep(0.04)
    pytest.fail("worker did not finish")


def upload(client, name, data, purpose):
    response = client.post(
        "/api/rag/media",
        files={"file": (name, data)},
        data={"purpose": purpose},
    )
    response.raise_for_status()
    return response.json()


@pytest.mark.parametrize(("question", "expected"), [
    ("请给这段太极视频打个分，并解释扣分点。", True),
    ("评估一下我的动作", True),
    ("这段练习能得几分？", True),
    ("根据评分标准给我的视频评分", True),
    ("请按评分标准打分", True),
    ("请给我的视频评分并解释评分规则", True),
    ("我这个动作标准不标准？", True),
    ("她的動作規範嗎？", True),
    ("帮我看看我的动作有没有问题", True),
    ("Can you score this video?", True),
    ("Is her Tai-Chi exercise informal?", True),
    ("我接下来怎么练？", False),
    ("我的得分是82分，课件里云手怎么做？", False),
    ("My score was 82. What are the steps for Cloud Hands?", False),
    ("请详细解释结果，并给出练习建议。", False),
    ("标准的云手应该怎么做？", False),
    ("评分标准是什么？比赛中如何给动作打分？", False),
    ("评分需要哪些资料？", False),
    ("怎么翻译“给我的视频打分”这句话？", False),
    ("请按评分标准解释云手", False),
    ("如何判断我的动作是否规范？", False),
    ("不需要给这个视频评分，请讲课件里的云手。", False),
    ("How do I score my own practice?", False),
    ("Don't score my video. What does the course say about breathing?", False),
])
def test_current_question_scoring_intent(question, expected):
    assert requests_assessment(question) is expected


@pytest.mark.parametrize("model_action", ["score", "inspect"])
def test_knowledge_turn_cannot_access_private_or_scoring_tools(work, monkeypatch, model_action):
    corpus = work / "corpus"
    corpus.mkdir()
    (corpus / "云手.jpg").write_bytes(photo("red"))
    library = Library(work / "rag", corpus)
    scoring = Scoring(library)
    def unexpected(*args, **kwargs):
        pytest.fail("A knowledge question tried to access a private practice or scoring tool")
    monkeypatch.setattr(library, "practice", unexpected)
    monkeypatch.setattr(library, "frames", unexpected)
    monkeypatch.setattr(scoring, "check", unexpected)
    prompts = []
    model = fake_qwen([], prompts=prompts, forced_action=model_action)
    with TestClient(create_app(library, model, scoring)) as client:
        response = client.post("/api/rag/ask", json={
            "question": "不用评分，只介绍云手。",
            "practice_id": "1" * 32, "task_id": "2" * 32,
            "comparison": {"reference_id": "3" * 32, "version": 1, "action_id": "云手",
                           "view": "front", "side": "neutral"},
            "history": [{"question": "给我的练习评分", "answer": "上次评分 82 分。"}],
        })
        response.raise_for_status()
        result = response.json()
        assert result["tools"] == ["retrieve"] and result["assessment"] is None
        assert result["sources"][0]["name"] == "云手.jpg" and result["model_error"] is None
        route, answer = dict(prompts)["route"], dict(prompts)["answer"]
        assert route["available"] == ["retrieve", "finish"] and route["practice"] is None
        assert "82" not in json.dumps(answer, ensure_ascii=False)


def test_empty_knowledge_search_does_not_answer_from_a_previous_score(work):
    corpus = work / "corpus"
    corpus.mkdir()
    prompts = []
    with TestClient(create_app(Library(work / "rag", corpus), fake_qwen([], prompts=prompts))) as client:
        result = client.post("/api/rag/ask", json={
            "question": "那云手怎么练？", "task_id": "1" * 32,
            "history": [{"question": "请打分", "answer": "上次评分 82 分。"}],
        }).json()
        assert result["tools"] == ["retrieve"] and result["assessment"] is None
        assert not result["sources"] and "补充招式名称" in result["answer"]
        assert [operation for operation, _ in prompts] == ["route"]


def test_uploaded_image_question_reads_the_selected_pixels_without_an_assessment(work, monkeypatch):
    folder = work / "corpus"
    folder.mkdir()
    lib = Library(work / "rag", folder)
    scorer = Scoring(lib)
    monkeypatch.setattr(scorer, "check", lambda *args: pytest.fail("visual identification invoked scoring"))
    seen = []
    def observe(question, pixels):
        assert len(pixels) == 1
        seen.append(pixels[0])
        return {"description": "画面中是一块红色区域。" if len(seen) == 1 else "画面中是一块蓝色区域。",
                "person_visible": False, "search_terms": "太极"}
    with TestClient(create_app(lib, fake_qwen([], observe=observe), scorer)) as client:
        first = upload(client, "任意名字.jpg", photo("red"), "practice")
        second = upload(client, "任意名字.jpg", photo("blue"), "library")
        for key, item, content in [("practice_id", first, "红色"), ("library_media_id", second, "蓝色")]:
            result = client.post("/api/rag/ask", json={"question": "这个是在做什么", key: item["id"]}).json()
            assert result["tools"] == ["inspect"] and result["assessment"] is None
            assert content in result["answer"] and not result["sources"] and result["model_error"] is None
            assert seen[-1] == lib.picture(item["id"], 0, library_only=False)
        assert seen[0] != seen[1]
        assert client.post("/api/rag/ask", json={"question": "这个是在做什么", "library_media_id": first["id"]}).status_code == 404
        assert client.post("/api/rag/ask", json={
            "question": "这个是在做什么", "library_media_id": second["id"], "practice_id": first["id"]
        }).status_code == 422
    with TestClient(create_app(lib, fake_qwen([], offline=True))) as client:
        failed = client.post("/api/rag/ask", json={"question": "这张照片里的人在干什么？", "practice_id": first["id"]}).json()
        assert failed["model_error"] and "读取这次上传的画面" in failed["answer"] and not failed["sources"]


@pytest.mark.parametrize(("question", "scope", "accept"), [
    ("What is the man doing?", "practice", True),
    ("what a man doing", "library", False),
])
def test_image_action_matches_examples_then_text_on_first_turn(work, text_export, monkeypatch, question, scope, accept):
    corpus = work / "corpus"
    corpus.mkdir()
    (corpus / "example.jpg").write_bytes(photo("green"))
    library = Library(work / "rag", corpus, text_library=text_export[0])
    monkeypatch.setattr(TextLibrary, "query_vector", lambda *_: None)
    prompts, stages = [], []

    def observe(_, pixels):
        assert pixels == [selected_pixels]
        return {"description": "The man stands with his arms raised.", "search_terms": "抬臂"}

    def match(payload, pixels):
        assert pixels[0] == selected_pixels
        rows = payload["candidates"]
        if rows[0].get("kind") == "image":
            stages.append("example")
            assert all("file" not in row for row in rows)
            assert len(pixels) == 2 and pixels[1] != selected_pixels
            return 1
        stages.append("text")
        assert "云手" in payload["reference"] and len(pixels) == 1
        entry = next(row for row in rows if row["heading"] == "云手观察")
        return entry["id"] if accept else 0

    model = fake_qwen([], prompts=prompts, observe=observe, match=match)
    with TestClient(create_app(library, model)) as client:
        wait_for(lambda: client.get("/api/rag/status"), lambda status: status["captions"]["ready"] == 1)
        with closing(library.connect()) as db, db:
            db.execute("UPDATE frame SET caption='云手：双臂抬起'")
        item = upload(client, "unrelated-filename.jpg", photo("blue"), scope)
        selected_pixels = library.picture(item["id"], 0, library_only=False)
        key = "practice_id" if scope == "practice" else "library_media_id"
        result = client.post("/api/rag/ask", json={"question": question, key: item["id"]}).json()
        assert result["tools"] == ["inspect", "retrieve"] and result["assessment"] is None
        assert stages == ["example", "text"] and not result["model_error"]
        if accept:
            paper, example = result["sources"]
            assert paper["chunk_id"] == "def" and example["kind"] == "image"
            assert "p. 9" not in result["answer"] and "example.jpg" not in result["answer"]
            assert "[1]" not in result["answer"] and "body stays upright" in result["answer"]
            assert prompts[-1][1]["sources"][0]["text"] == paper["caption"]
            assert client.get(paper["url"]).status_code == 200
        else:
            assert [s["kind"] for s in result["sources"]] == ["image"]
            assert "couldn’t match" not in result["answer"] and "[1]" not in result["answer"]
            assert prompts[-1][1]["sources"][0]["text"] == result["sources"][0]["caption"]


@pytest.mark.parametrize(("matched", "has_reading", "valid_cue"), [
    (True, True, True), (True, True, False), (True, False, True), (True, False, False), (False, False, False),
])
def test_partial_pose_uses_the_named_reference_for_a_second_explanation(work, text_export, monkeypatch, matched, has_reading, valid_cue):
    path, vectors = text_export
    source_text = "手挥琵琶的定势需要后坐，主要由后腿承重。"
    with closing(sqlite3.connect(path)) as db, db:
        data = dict(title="手挥琵琶教学", page_start=3, page_end=3, text=source_text)
        db.execute("INSERT INTO chunks VALUES(?,?,?)", (20, "pipa", json.dumps(data)))
        db.execute("INSERT INTO vectors VALUES(?,?,?)", (20, source_text, vectors[0].tobytes()))
    corpus = work / "corpus"
    corpus.mkdir()
    lib = Library(work / "rag", corpus, text_library=path)
    course = "1" * 32
    next_step = "2.虚步合手：两臂屈肘合抱，右手与左肘相对。左脚跟着地。"
    lesson = "1.跟步展臂：右臂略向前伸。右脚向前收拢半步。\n" + next_step
    with closing(lib.connect()) as db, db:
        db.execute("INSERT INTO course VALUES(?,?,?,?)", (course, "lesson.pptx", "太极教学", "test"))
        db.execute("INSERT INTO course_page VALUES(?,?,?,?)", (course, 12, "五：手挥琵琶", lesson))
    monkeypatch.setattr(TextLibrary, "query_vector", lambda *_: None)
    seen, prompts = [], []
    observation = "两人在草地上练习。前面的人左腿在前，右臂前伸，左臂后展。"

    def select(payload, pixels):
        rows = payload["candidates"]
        if "reference_form" in payload:
            seen.append("reading")
            assert payload["reference_form"] == "手挥琵琶" and not pixels
            return rows[0]["id"] if has_reading else 0
        assert pixels and payload["observation"] == observation
        if rows[0]["kind"] == "page":
            seen.append("reference")
            return rows[0]["id"] if matched else 0
        seen.append("direct")
        return 0

    def observe(*_):
        return {"description": observation, "search_terms": "手挥琵琶 展臂 右臂前伸"}

    cue = None if valid_cue else 999
    with TestClient(create_app(lib, fake_qwen([], prompts=prompts, match=select, observe=observe, shared=cue))) as client:
        item = upload(client, "两人在草地.jpg", photo("green"), "practice")
        result = client.post("/api/rag/ask", json={"practice_id": item["id"], "question": "像哪一式？为什么？"}).json()
        assert result["tools"] == ["inspect", "retrieve"] and result["model_error"] is None
        if not matched:
            assert seen == ["reference", "direct"] and not result["sources"] and not prompts
            assert "手挥琵琶" not in result["answer"]
            return
        assert seen == ["reference", "direct", "reading"]
        answer = result["answer"]
        assert "「手挥琵琶」" in answer and "已移重心" not in answer
        assert all(word not in answer for word in ("辨认要点", "资料", "文献", "课件", "第 12 页", "[1]", "[2]"))
        if valid_cue:
            assert "有些像「手挥琵琶」" in answer and "右臂前伸" in answer
        else:
            assert "可能接近「手挥琵琶」" in answer
        assert "没有找到" not in answer and result["assessment"] is None
        assert [name for name, _ in prompts] == ["compare", "answer"]
        assert any(p["visible"] == "右臂前伸" and p["reference"] == "右臂略向前伸" for p in prompts[0][1])
        assert all(p["reference"] in lesson for p in prompts[0][1])
        assert not any("收拢半步" in p["reference"] or "脚跟着地" in p["reference"] for p in prompts[0][1])
        evidence = prompts[1][1]
        reader = client.get(result["sources"][0]["url"])
        assert reader.is_success and all(line in reader.text for line in lesson.splitlines())
        if has_reading:
            assert result["sources"][1]["about_form"] == "手挥琵琶" and result["sources"][1]["page"] == 3
            assert source_text in client.get(result["sources"][1]["url"]).text
            assert evidence["sources"][0]["text"] == source_text and "重量落到后腿上" in answer
        else:
            assert evidence["sources"][0]["text"] == (next_step if valid_cue else lesson)
            assert "两个肘弯起来" in answer and result["sources"][0]["page"] == 12


def test_photo_synthesizes_four_verified_passages_across_both_searches(work, text_export, monkeypatch):
    path, vectors = text_export
    steps = {"合手": "双手在身前相合。", "步型": "左脚跟轻轻着地。", "重心": "重心向后回到右腿。",
             "手臂": "右臂向前伸展，手腕放松。"}
    with closing(sqlite3.connect(path)) as db, db:
        for i, (title, detail) in enumerate(steps.items(), 20):
            excerpt = "手挥琵琶。" + detail + "白鹤亮翅，右手上举。"
            data = json.dumps({"title": title, "text": excerpt, "page_start": i})
            db.execute("INSERT INTO chunks VALUES(?,?,?)", (i, title, data))
            db.execute("INSERT INTO vectors VALUES(?,?,?)", (i, excerpt, vectors[0].tobytes()))
    corpus = work / "corpus"
    corpus.mkdir()
    lib = Library(work / "rag", corpus, text_library=path)
    with closing(lib.connect()) as db, db:
        course = "2" * 32
        db.execute("INSERT INTO course VALUES(?,?,?,?)", (course, "forms.pptx", "动作", "test"))
        db.executemany("INSERT INTO course_page VALUES(?,?,?,?)", [
            (course, 12, "五：手挥琵琶", "右臂向前伸展。"), (course, 8, "三：白鹤亮翅", "右手上举。")])
    monkeypatch.setattr(TextLibrary, "query_vector", lambda *_: None)
    prompts = []

    def select(payload, pixels):
        rows = payload["candidates"]
        if rows[0]["kind"] == "page":
            return next(r["id"] for r in rows if "手挥琵琶" in r["heading"])
        assert all("白鹤亮翅" not in "".join(r["sentences"].values()) for r in rows)
        def select_detail(row):
            sentence = next(i for i, text in row["sentences"].items() if steps[row["heading"]] == text)
            return {"source": row["id"], "sentence": int(sentence)}
        if "reference_form" in payload:
            assert not pixels and payload["already_selected"] == [steps["合手"]]
            return [select_detail(r) for r in rows]
        arms = next(r for r in rows if r["heading"] == "合手")
        foot = next(r["id"] for r in rows if r["heading"] == "步型")
        valid = select_detail(arms)
        return [valid, valid, {"source": foot, "sentence": 999}, {"source": 999, "sentence": 1}]

    def observe(question, _):
        visual_query = "白鹤亮翅" if "哪里像" in question else "手挥琵琶"
        return {"description": "前方的人右臂向前伸展。", "search_terms": visual_query + " 右臂前伸"}
    with TestClient(create_app(lib, fake_qwen([], prompts=prompts, match=select, observe=observe))) as client:
        photo_id = upload(client, "练习.jpg", photo("green"), "practice")["id"]
        result = client.post("/api/rag/ask", json={"practice_id": photo_id, "question": "这个人在做什么？请附出处。"}).json()
        assert not result["model_error"] and result["tools"] == ["inspect", "retrieve"]
        *papers, page = result["sources"]
        assert page["kind"] == "page" and page["page"] == 12
        assert {s["caption"] for s in papers} == set(steps.values())
        assert not papers[0].get("about_form") and all(s["about_form"] == "手挥琵琶" for s in papers[1:])
        writing = next(data for kind, data in prompts if kind == "answer")
        assert [r["text"] for r in writing["sources"]] == [s["caption"] for s in papers]
        assert "[5]" in result["answer"] and "[1]" in result["answer"]
        followup = client.post("/api/rag/ask", json={
            "question": "哪里像？", "practice_id": photo_id,
            "history": [{"question": "这个人在做什么？", "answer": "这个姿势有些像手挥琵琶。"}],
        }).json()
        assert any(s.get("heading") == "五：手挥琵琶" for s in followup["sources"])


def test_full_visual_candidate_list_leaves_room_for_requested_weight_instruction():
    form = "手挥琵琶"
    quotes = ["左臂向前伸展。", "双手收在胸前。", "双肘微微弯曲。", "两脚前后分开。"]
    direct = [TextPassage(str(i), form, i, i, q) for i, q in enumerate(quotes, 1)]
    weight = TextPassage("weight", form, 6, 6, "后坐时重心落到右腿上。")
    example = CoursePage("course", "课程", "lesson.pptx", 4, "五：手挥琵琶", "双手收在胸前。", None, None)

    class Catalog:
        text_library = True

        def frames(self, _):
            return []

        def search_text(self, query, limit, *, form):
            return [weight] if query == "手挥琵琶 重心" else direct

    class Matcher:
        def chat(self, _, prompt, images, *, output, max_tokens):
            data = json.loads(prompt)
            if "reference_form" in data:
                assert data["requested_details"] == ["重心"] and len(data["already_selected"]) == 3
            return output(matches=[{"source": r["id"], "sentence": 1} for r in data["candidates"]])

    sources = match_attachment(Catalog(), Matcher(), {"id": "photo"}, "展臂", "两手在前", [example],
                               focus="手脚和重心怎样配合？")
    assert len(sources) == 5 and sources[-1] == example
    assert any(s.id == "weight" and s.about_form == form for s in sources[:-1])
    assert any("两脚" in s.excerpt for s in sources[:-1])


def test_numeric_evidence_choices_keep_complete_source_sentences_at_window_edges():
    text = "课程背景介绍。右手抬到肩部高度。左腿屈膝并向前迈步。另一个动作开始。"
    assert evidence_sentences(text, "到肩部高度。左腿屈膝") == {
        1: "右手抬到肩部高度。", 2: "左腿屈膝并向前迈步。"
    }


def test_whole_routine_cues_are_not_used_to_identify_one_photo():
    outline = CoursePage("course", "课程", "lesson.pptx", 56, "二十四式太极拳口令",
                         "1.起势 2.野马分鬃 3.白鹤亮翅", None, None)
    library = Mock(text_library=None)
    library.courseware.pages.return_value = [outline]
    library.search.return_value = [outline]
    library.frames.return_value = []
    model = Mock()
    assert match_attachment(library, model, {"id": "photo"}, "弓步", "左腿屈膝", []) == []
    model.chat.assert_not_called()


def test_image_identification_cites_a_course_page_only_for_matching_file_contents(work):
    deck, original = KNOWLEDGE_ROOT / COURSE_FILE, KNOWLEDGE_ROOT / "TaiChi/media/original/image123.png"
    if not deck.is_file() or not original.is_file():
        pytest.skip("本地教学课件和配图未安装")
    corpus = work / "corpus"
    corpus.mkdir()
    lib = Library(work / "rag", corpus, deck)
    def observe(question, pixels):
        if "文件内容完全相同" in question:
            assert "十三：右蹬脚" in question and "两手交叉" not in question and len(pixels) == 1
            return {"description": "照片里的人在做右蹬脚。", "visible_features": [
                "一条腿着地，另一条腿向前抬起。", "双手呈抱拳状。"], "search_terms": "右蹬脚"}
        return {"description": "这是单色画面。", "search_terms": ""}
    with TestClient(create_app(lib, fake_qwen([], observe=observe))) as client:
        actual = upload(client, "重命名.png", original.read_bytes(), "practice")
        decoy = upload(client, "image123.jpg", photo("blue"), "practice")
        q = "这个是在做什么"
        result = client.post("/api/rag/ask", json={"question": q, "practice_id": actual["id"]}).json()
        assert result["assessment"] is None and result["tools"] == ["inspect", "retrieve"]
        assert "第 30 页" not in result["answer"] and "右蹬脚" in result["answer"]
        assert result["sources"][0]["page"] == 30
        assert "向前抬起" in result["answer"] and "抱拳" not in result["answer"]
        assert "#media-" in result["sources"][0]["url"] and client.get(result["sources"][0]["url"]).status_code == 200
        other = client.post("/api/rag/ask", json={"question": q, "practice_id": decoy["id"]}).json()
        assert other["answer"] == "这是单色画面。" and not other["sources"]


def test_identifying_a_new_photo_does_not_mix_in_instructions_from_similar_images(work):
    corpus = work / "corpus"
    corpus.mkdir()
    (corpus / "raised arm.jpg").write_bytes(photo("green"))
    prompts = []
    lib = Library(work / "rag", corpus)
    with TestClient(create_app(lib, fake_qwen([], prompts=prompts))) as client:
        asset = upload(client, "another-photo.jpg", photo("blue"), "practice")
        payload = {"question": "这个是在做什么", "practice_id": asset["id"]}
        result = client.post("/api/rag/ask", json=payload).json()
        assert result["answer"] == "图中人物把手臂向前抬起，身体保持直立。"
        assert result["assessment"] is None and not result["sources"]
        assert not prompts
        followup = client.post("/api/rag/ask", json={
            **payload, "question": "结合课件讲讲练习要点",
            "history": [{"question": payload["question"], "answer": result["answer"]}],
        }).json()
        assert followup["assessment"] is None and followup["sources"]
        assert "相关课件与资料" not in followup["answer"] and "[1]" not in followup["answer"]
        assert "手臂抬起" in followup["answer"] and followup["sources"]
        assert prompts[0][1]["sources"][0]["file"] == "raised arm.jpg"


def test_followup_uses_history_for_search_and_current_sources_for_answer(work):
    folder = work / "Tai-Chi-media"
    folder.mkdir()
    (folder / "raised arm.jpg").write_bytes(photo("green"))
    history = [{"question": "刚才看的是哪个动作？", "answer": "上一轮讨论了云手。"}]
    prompts = []
    with TestClient(
        create_app(Library(work / "rag", folder), fake_qwen([], prompts=prompts))
    ) as app:
        question = "这个动作叫什么？"
        response = app.post(
            "/api/rag/ask", json={"question": question, "history": history}
        )
        response.raise_for_status()
        assert {kind for kind, _ in prompts} == {"route", "answer"}
        route, answer = dict(prompts)["route"], dict(prompts)["answer"]
        assert route["history"] == history and route["question"] == question
        assert "history" not in answer and answer["question"] == question
        assert answer["retrieval_query"] == "raised arm" and answer["sources"]
        assert (
            app.post(
                "/api/rag/ask", json={"question": question, "history": history * 5}
            ).status_code
            == 422
        )


def test_invalid_router_output_still_uses_model_for_answer(work):
    corpus = work / "corpus"
    corpus.mkdir()
    (corpus / "太极.jpg").write_bytes(photo("green"))
    prompts = []
    model = fake_qwen([], prompts=prompts, invalid_route=True)
    with TestClient(create_app(Library(work / "rag", corpus), model)) as client:
        result = client.post("/api/rag/ask", json={"question": "找几张太极照片"}).json()
        assert result["tools"] == ["retrieve"] and result["model_error"] is None
        assert result["sources"] and "[1]" not in result["answer"] and "手臂抬起" in result["answer"]
        assert [kind for kind, _ in prompts] == ["route", "answer"]


def test_corpus_isolation_retrieval_and_images(work, jobs):
    folder = work / "Tai-Chi-media"
    folder.mkdir()
    (folder / "opaque.jpg").write_bytes(photo("green"))
    library = Library(work / "rag", folder)
    calls = []
    with TestClient(
        scoring_app(jobs=jobs, ui=False), base_url="http://score.test/api/v1/"
    ) as standalone:
        with TestClient(
            create_app(library, fake_qwen(calls), Scoring(library, standalone))
        ) as app:
            wait_for(
                lambda: app.get("/api/rag/status"),
                lambda s: s["captions"]["ready"] == 1,
            )
            knowledge = upload(app, "示范.jpg", photo("red"), "library")
            assert upload(app, "示范.jpg", photo("red"), "library") == knowledge
            practice = upload(app, "private-practice.jpg", photo("blue"), "practice")
            search = app.post(
                "/api/rag/ask", json={"question": "Find a raised arm"}
            ).json()
            assert search["tools"] == ["retrieve"] and "[1]" not in search["answer"]
            assert any(s["name"] == "opaque.jpg" for s in search["sources"])
            assert (
                app.get(search["sources"][0]["preview"]).headers["content-type"]
                == "image/jpeg"
            )
            assert app.get(f"/api/rag/sources/{practice['id']}/0").status_code == 404
            thumbnail = app.get(f"/api/rag/practices/{practice['id']}/preview")
            assert (
                thumbnail.status_code == 200
                and thumbnail.headers["content-type"] == "image/jpeg"
            )
            assert (
                app.get(f"/api/rag/practices/{knowledge['id']}/preview").status_code
                == 404
            )
            described = app.post(
                "/api/rag/ask",
                json={
                    "question": "这张照片中手臂在哪里？",
                    "practice_id": practice["id"],
                },
            ).json()
            assert described["tools"] == ["inspect", "retrieve"]
            assert described["assessment"] is None
            assert described["answer"].startswith("图中人物把手臂向前抬起")
            assert (
                app.post(
                    "/api/rag/ask",
                    json={"question": "规范吗", "practice_id": knowledge["id"]},
                ).status_code
                == 404
            )
            form = app.post(
                "/api/rag/ask",
                json={"question": "她这个姿势规范吗？", "practice_id": practice["id"]},
            ).json()
            assert {"score", "inspect", "retrieve"} == set(form["tools"])
            assert (
                form["assessment"]["status"] == "static"
                and form["assessment"]["score"] is None
            )
            assert form["assessment"]["angles_deg"] and "定格" in form["answer"]
            assert form["model_error"] is None
            assert "这次测量可以用来对照同一阶段的姿态。" in form["answer"]
            assert form["answer"].index("结果解读") < form["answer"].index("练习建议") < form["answer"].index("测量明细")
            assert "1. 把这张定格照片与同招式" in form["answer"]
            assert "相同动作阶段暂停" in form["answer"]
            followup = app.post("/api/rag/ask", json={
                "question": "请详细解释结果，并给出练习建议。",
                "practice_id": practice["id"],
                "history": [{"question": "我的动作规范吗？", "answer": form["answer"][:1100]}],
            }).json()
            assert followup["tools"] == ["retrieve"] and followup["assessment"] is None
            report = app.post("/api/rag/ask", json={
                "question": "请详细解释我的评分结果，并给出练习建议。",
                "practice_id": practice["id"],
            }).json()
            assert report["tools"][0] == "score" and report["assessment"]["status"] == "static"
            assert "结果解读" in report["answer"] and "练习建议" in report["answer"]
            assert practice["id"] not in {s["media_id"] for s in form["sources"]}
            assert (
                not standalone.get("tasks").json()
                and not standalone.get("references").json()
            )
            assert any("观察用户" in system and images == 1 for system, images in calls)
            assert (
                app.post(
                    "/api/rag/media",
                    data={"purpose": "practice", "consent": True},
                    files={"file": ("bad.png", b"invalid")},
                ).status_code
                == 422
            )
    assert Library(work / "rag", folder).counts() == {"image": 2}


def test_video_reuses_standalone_taichi_report(work, jobs, video):
    folder = work / "Tai-Chi-media"
    folder.mkdir()
    (folder / "资料.mp4").write_bytes(video.read_bytes())
    library = Library(work / "rag", folder)
    calls = []
    with TestClient(
        scoring_app(jobs=jobs, ui=False), base_url="http://score.test/api/v1/"
    ) as standalone:
        meta = dict(
            action_id="云手",
            view="front",
            side="neutral",
            exercise="taichi",
            source="fixture",
            consent=True,
        )
        ref = standalone.post(
            "references",
            data={"metadata": json.dumps(meta)},
            files={"file": ("ref.mp4", video.read_bytes())},
        ).json()
        wait_for(
            lambda: standalone.get("tasks/" + ref["task_id"]),
            lambda t: t["status"] == "completed",
        )
        compare = dict(
            reference_id=ref["reference_id"],
            version=1,
            action_id="云手",
            view="front",
            side="neutral",
        )
        with TestClient(
            create_app(library, fake_qwen(calls), Scoring(library, standalone))
        ) as app:
            assert len(app.get("/api/rag/references").json()) == 1
            practice = upload(app, "练习.mp4", video.read_bytes(), "practice")
            lesson = app.post("/api/rag/ask", json={
                "question": "我接下来怎么练？", "practice_id": practice["id"], "comparison": compare,
            }).json()
            assert lesson["tools"] == ["retrieve"] and lesson["assessment"] is None
            assert len(standalone.get("tasks").json()) == 1
            payload = {
                "question": "Is her Tai-Chi exercise informal?",
                "practice_id": practice["id"],
            }
            without_ref = app.post("/api/rag/ask", json=payload).json()
            auto_task = without_ref["assessment"]["task_id"]
            wait_for(lambda: app.get("/api/rag/tasks/" + auto_task), lambda t: t["score_ready"])
            auto = app.post("/api/rag/ask", json=payload | {"task_id": auto_task}).json()
            report = auto["assessment"]
            assert report["reference_selection"] == "automatic" and report["reference_id"] == ref["reference_id"]
            assert report["recognition"]["method"] == "skeleton_sequence"
            assert report["recognition"]["segments"][0]["name"] == "云手"
            recognition = app.post("/api/rag/ask", json=payload | {"question": "识别招式并标出起止时间"}).json()
            assert recognition["assessment"]["task_id"] == auto_task
            assert "招式时间轴" in recognition["answer"] and "云手" in recognition["answer"]
            assert "°" not in auto["answer"] and "选择评分参考" not in auto["answer"]
            assert report["status"] == "scored" and report["frame_pairs"]
            pair = report["frame_pairs"][0]
            for side in ("practice", "reference"):
                assert 0 < pair[side]["angle_deg"] <= 180 and pair[side]["time_ms"] >= 0
                path = pair[side]["url"].split("/api/v1/")[1]
                pixels = standalone.get(path).raise_for_status()
                assert pixels.headers["content-type"] == "image/jpeg"
                with Image.open(io.BytesIO(pixels.content)) as picture:
                    assert picture.width > 100 and picture.height > 100
            assert app.post("/api/rag/ask", json=payload).json()["assessment"]["task_id"] == auto_task
            wrong = app.post("/api/rag/ask", json=payload | {"comparison": compare, "task_id": auto_task}).json()
            assert wrong["assessment"]["status"] == "unavailable"
            assert len(standalone.get("tasks").json()) == 2
            payload["comparison"] = compare
            first = app.post("/api/rag/ask", json=payload).json()
            tid = first["assessment"]["task_id"]
            wait_for(
                lambda: app.get("/api/rag/tasks/" + tid),
                lambda t: t["status"] == "completed",
            )
            result = app.post("/api/rag/ask", json=payload | {"task_id": tid}).json()
            measured = result["assessment"]
            aid = standalone.get("tasks/" + tid).json()["assessment_id"]
            original = standalone.get("assessments/" + aid).json()
            assert measured["status"] == original["score_status"] == "scored"
            assert measured["score"] == original["score"] and measured[
                "report_url"
            ].endswith(aid)
            assert str(original["score"]) in result["answer"]
            demo = measured["demonstration"]
            assert demo["action"] == "云手" and demo["phase"] == 1
            _, practice_steps = feedback_evidence(measured, "video")
            assert any("《云手》第 1 段" in step.action for step in practice_steps)
            assert demo["url"].endswith(f"/api/v1/assessments/{aid}/reference?phase=1")
            assert standalone.get("assessments/" + aid + "/reference?phase=1").headers["content-type"] == "video/mp4"
            imported = app.get(f"/api/rag/assessments/{aid}/practice").json()
            assert imported["assessment"]["demonstration"] == demo
            assert imported["assessment"]["assessment_id"] == aid and str(measured["score"]) in imported["answer"]
            assert len(standalone.get("tasks").json()) == 3
            settings = measured["repeat_settings"]
            assert settings == compare | {"repeat_of": aid}
            replay = app.post("/api/rag/ask", json=payload | {"comparison": settings}).json()
            next_task = replay["assessment"]["task_id"]
            assert next_task != tid
            wait_for(lambda: app.get("/api/rag/tasks/" + next_task), lambda t: t["score_ready"])
            again = app.post("/api/rag/ask", json=payload | {"comparison": settings, "task_id": next_task}).json()
            assert again["assessment"]["repeat_comparison"]["reason"] == "same_recording"
            assert again["assessment"]["demonstration"]["phase"] == demo["phase"]
            invalid = standalone.post("assessments", files={"file": ("x.mp4", video.read_bytes())},
                                      data={"reference_id": compare["reference_id"], "reference_version": 1,
                                            "metadata": json.dumps(meta | {"view": "back", "repeat_of": aid})})
            assert invalid.status_code == 422


def test_score_stream_precedes_teaching_and_only_accepts_supported_form_tip(work, monkeypatch):
    folder = work / "corpus"
    folder.mkdir()
    library = Library(work / "rag", folder)
    score = Scoring(library)
    aid = "a" * 32
    demo = dict(action="云手", phase=2, name_verified=True, focus="双肘开合")
    monkeypatch.setattr(score, "assessment", lambda ident: dict(
        assessment_id=ident, status="partial", score=None, demonstration=demo, events=[], subscores={}))
    model = fake_qwen([])
    passage = TextPassage("chunk", "云手练习", 2, 2, "云手。转腰带动手臂缓缓横移，肘关节保持微屈。")
    cue = "横移时让肘部留一点弯。"
    def chat(system, prompt, pictures=(), *, output=None, **kwargs):
        if output is TeachingTip:
            data = json.loads(prompt)
            assert data["form"] == "云手" and data["teaching_material"][0]["text"] in passage.excerpt
            return TeachingTip(source=1, text=cue)
        if output is PracticeFeedback:
            return PracticeFeedback(summary=["本次仅局部可比。"], explanation=[1], suggestions=[1])
        if output is Review:
            return Review(supported=[1])
        assert output is SupportedSentences
        return SupportedSentences(supported=[])
    monkeypatch.setattr(model, "chat", chat)
    with TestClient(create_app(library, model, score)) as client:
        monkeypatch.setattr(library, "text_library", object())
        def retrieve(query, limit, **kwargs):
            assert kwargs == {"form": "云手", "teaching_only": True} and "双肘" in query
            return [passage]
        monkeypatch.setattr(library, "search_text", retrieve)
        events = [json.loads(line) for line in client.post("/api/rag/ask/stream", json={
            "question": "跟练本次评分的示范动作", "assessment_id": aid}).text.splitlines()]
        assert [e["type"] for e in events] == ["assessment_ready", "practice_tip", "result"]
        assert "teaching_tip" not in events[0]["assessment"]["demonstration"]
        result = events[-1]["result"]
        assert result["assessment"]["demonstration"]["teaching_tip"] == cue and result["tools"] == ["score", "retrieve"]

        def missing_report(_):
            raise ScoringError("找不到这次评分报告", 404)
        monkeypatch.setattr(score, "assessment", missing_report)
        missing = client.post("/api/rag/ask", json={"question": "打开我的评分报告", "assessment_id": aid}).json()
        assert missing["tools"] == ["score"] and missing["answer"] == "找不到这次评分报告"


def test_chat_remembers_the_video_after_an_interrupted_reply_and_restart(work, video, monkeypatch):
    folder = work / "corpus"
    folder.mkdir()
    library = Library(work / "rag", folder)
    observed = "画面中左腿弯曲、右腿伸直。"
    model = fake_qwen([], observe=lambda *_: {"description": observed, "search_terms": "弓步"})
    chat = {"conversation_id": "practice-chat"}
    with TestClient(create_app(library, model)) as app:
        practice = upload(app, "课堂录像.mp4", video.read_bytes(), "practice")
        def interrupt(*args, **kwargs):
            raise RuntimeError("interrupted after inspection")
        monkeypatch.setattr(library, "search", interrupt)
        first = chat | {"turn_id": "describe", "practice_id": practice["id"], "question": "这是在做什么？"}
        events = [json.loads(line) for line in app.post("/api/rag/ask/stream", json=first).text.splitlines()]
        assert [e["type"] for e in events] == ["observation", "error"]
        assert observed in events[0]["text"]

    reopened = Library(work / "rag", folder)
    score = Scoring(reopened)
    pictures = []
    def match(method, path, **kwargs):
        if path == "status":
            return {"config": "fixture"}
        if path == "references":
            return [dict(taichi=True, reference_id="a"*32, version=1, status="ready")]
        assert method == "POST" and path == "taichi/match-reference"
        pictures.extend(file[1][1] for file in kwargs["files"])
        return {"comparison": None, "reason": "没有找到能对应的示范片段。"}
    monkeypatch.setattr(score, "request", match)
    monkeypatch.setattr(score, "posture", lambda _: {"status": "static", "angles_deg": {"左膝": 90}, "score": None})
    with TestClient(create_app(reopened, fake_qwen([]), score)) as app:
        for _ in range(5):
            assert app.post("/api/rag/ask", json=chat | {"question": "你好"}).is_success
        filename = app.post("/api/rag/ask", json=chat | {"question": "刚才的视频叫什么名字？"}).json()
        assert filename["tools"] == [] and "课堂录像.mp4" in filename["answer"]
        followup = chat | {"turn_id": "assess", "question": "我的动作标准吗？"}
        events = [json.loads(line) for line in app.post("/api/rag/ask/stream", json=followup).text.splitlines()]
        answer = events[-1]["result"]
        assert answer["assessment"]["status"] == "no_match" and answer["attachment"]["id"] == practice["id"]
        assert pictures == [r["jpeg"] for r in reopened.frames(practice["id"])]
        assert "对应的示范" in answer["answer"] and "上传" not in answer["answer"] and answer["tools"] == ["score"]
        blank = app.post("/api/rag/ask", json={"conversation_id": "new-chat", "question": followup["question"]}).json()
        assert blank["assessment"]["status"] == "needs_practice"
        replaced = upload(app, "新练习.png", photo("red"), "practice")
        current = app.post("/api/rag/ask", json=chat | {"question": followup["question"], "practice_id": replaced["id"]}).json()
        assert current["assessment"]["status"] == "static" and current["attachment"]["id"] == replaced["id"]
        assert observed not in current["answer"]
        cleared = app.post("/api/rag/ask", json=chat | {"question": followup["question"], "clear_attachment": True}).json()
        assert cleared["assessment"]["status"] == "needs_practice"
        assert app.post("/api/rag/ask", json=chat | {"question": followup["question"]}).json()["assessment"]["status"] == "needs_practice"
        # Retrying an earlier bubble uses its original input, without rebinding later turns.
        assert app.post("/api/rag/ask", json=followup).json()["attachment"]["id"] == practice["id"]
        assert app.delete("/api/rag/conversations/practice-chat").is_success
        assert not reopened.rows("SELECT 1 FROM chat_turn WHERE chat=?", ("practice-chat",))
        assert app.post("/api/rag/ask", json=chat | {"question": followup["question"]}).json()["assessment"]["status"] == "needs_practice"


def test_memory_keeps_template_and_report_with_their_own_attachment(work):
    from sma.rag.conversation import ConversationMemory
    from sma.rag.contracts import Question

    folder = work / "corpus"
    folder.mkdir()
    library = Library(work / "rag", folder)
    private = library.upload(io.BytesIO(photo("blue")), "blue.png", "practice")
    public = library.upload(io.BytesIO(photo("green")), "green.png", "library")
    memory = ConversationMemory(library)
    chat = {"conversation_id": "bound-template"}
    template = dict(reference_id="a"*32, version=3, action_id="云手", view="back", side="neutral")
    def begin(question, **fields):
        return memory.begin(Question(question=question, **chat, **fields))
    _, earlier, _ = begin("这是在做什么？", practice_id=private["id"], comparison=template)
    memory.remember(earlier, observation="双手横移。")
    evaluation, handle, previous = begin("我的动作标准吗？")
    assert evaluation.practice_id == private["id"] and evaluation.comparison.version == 3 and previous == "双手横移。"
    memory.remember(handle, result={"answer": "测量完成。", "assessment": {"assessment_id": "b"*32}, "sources": []})
    report, _, _ = begin("解释我的评分结果")
    assert report.assessment_id == "b"*32 and report.practice_id is None
    replacement, _, seen = begin("这是在做什么？", library_media_id=public["id"])
    assert replacement.library_media_id == public["id"] and replacement.practice_id is None and not seen
    fresh, _, _ = begin("解释我的评分结果")
    assert fresh.assessment_id is None and fresh.comparison is None and fresh.library_media_id == public["id"]
    memory.forget(chat["conversation_id"])
    memory.remember(handle, observation="late response")
    assert not library.rows("SELECT 1 FROM chat_turn WHERE chat=?", (chat["conversation_id"],))


def test_standalone_greetings_skip_tools_and_model(work):
    folder = work / "corpus"
    folder.mkdir()
    calls = []
    with TestClient(
        create_app(Library(work / "rag", folder), fake_qwen(calls, offline=True))
    ) as app:
        for question, greeting in [
            ("hello", "Hello"),
            (" Hi there! ", "Hello"),
            ("你好！", "你好"),
        ]:
            response = app.post("/api/rag/ask", json={"question": question})
            response.raise_for_status()
            reply = response.json()
            assert reply["answer"].startswith(greeting)
            assert reply["tools"] == [] and reply["sources"] == []
            assert reply["model_error"] is None and reply["assessment"] is None
        assert not calls

        search = app.post(
            "/api/rag/ask", json={"question": "Hello, find Tai Chi photos in the park."}
        ).json()
        assert search["tools"] == ["retrieve"]
        assert (
            "已连接到模型服务" in search["model_error"]
            and search["model"] in search["model_error"]
        )
        assessment = app.post(
            "/api/rag/ask", json={"question": "你好，我的动作规范吗？"}
        ).json()
        assert (
            "score" in assessment["tools"]
            and assessment["assessment"]["status"] == "needs_practice"
        )


def test_offline_routes_and_unscorable_explanation(work):
    folder = work / "corpus"
    folder.mkdir()
    library = Library(work / "rag", folder)
    with TestClient(create_app(library, fake_qwen([], offline=True))) as app:
        answer = app.post("/api/rag/ask", json={"question": "他的动作规范吗？"}).json()
        assert answer["assessment"]["status"] == "needs_practice"
        assert (
            answer["model_error"] is None
            and answer["tools"] == ["score"]
            and not answer["sources"]
            and "上传" in answer["answer"]
        )
    assert "43%" in score_text(
        {
            "status": "partial",
            "score": None,
            "segments": {"score": 76, "coverage": 0.43},
        }
    )
    assert "无法匹配" in score_text(
        {"status": "not_scorable", "score": None, "reason": "无法匹配"}
    )


@pytest.mark.parametrize("multichannel", [False, True])
def test_chat_uses_reference_coverage_and_visible_form_evidence(multichannel):
    phase = dict(index=2, name="云手", score=88, matched_frames=60, checks=[
        dict(id="cloud_hands", label="双手交替与横移", score=72, status="scored",
             review_interval_ms=[1200, 1800]),
        dict(id="cloud_step", label="横向开收步", score=None, status="insufficient_visibility"),
        dict(id="step_hand_timing", label="开收步与换手时序", score=90, status="scored",
             lag_ms=250, reference_lag_ms=220),
    ])
    segments = dict(coverage=1.0, score=88)
    report = dict(score_status="partial", score=None, reference_id="routine", reference_version=1,
                  subscores={}, events=[])
    if multichannel:
        report["motion"] = dict(profile="multichannel_v1", taichi_phases=[phase],
                                reference_coverage=.35, skeleton_segments=segments)
    else:
        report["taichi"] = dict(phases=[phase], reference_coverage=.35, assessed_segments=segments)

    def respond(request):
        if request.url.path.endswith("/tasks/practice"):
            return httpx.Response(200, json={"status": "completed", "assessment_id": "record"})
        assert request.url.path.endswith("/assessments/record")
        return httpx.Response(200, json=report)

    with httpx.Client(base_url="http://test/api/v1/", transport=httpx.MockTransport(respond)) as client:
        result = Scoring(None, client).result("practice")
    answer = score_text(result)
    assert result["score"] is None and result["matched_forms"] == ["云手"]
    assert "覆盖示范的 35%" in answer and "占本次练习的 100%" in answer
    assert "1.20–1.80 秒" in answer and "250 毫秒" in answer
    assert "横向开收步" in answer and "关节可见度不足而留空" in answer


@pytest.mark.parametrize("offline", [False, True])
def test_auto_review_handles_empty_library_and_service_outage(work, video, offline):
    folder = work / "corpus"
    folder.mkdir()
    library = Library(work / "rag", folder)
    def backend(request):
        if offline:
            raise httpx.ConnectError("unavailable", request=request)
        assert request.method == "GET"
        return httpx.Response(200, json={"config": "fixture"} if request.url.path.endswith("/status") else [])

    client = httpx.Client(
        base_url="http://score.test/api/v1/", transport=httpx.MockTransport(backend)
    )
    with TestClient(
        create_app(library, fake_qwen([], offline=True), Scoring(library, client))
    ) as app:
        practice = upload(app, "practice.mp4", video.read_bytes(), "practice")
        response = app.post(
            "/api/rag/ask",
            json={"question": "你好，我的动作规范吗？", "practice_id": practice["id"]},
        )
        response.raise_for_status()
        data = response.json()
        report = data["assessment"]
        assert report["status"] == ("unavailable" if offline else "no_match")
        assert ("无法连接" if offline else "没有可用的太极示范") in data["answer"]
        assert "选择" not in data["answer"] and not report.get("frame_pairs") and data["tools"] == ["score"]


def test_corpus_refresh_and_independent_upload_limits(work):
    folder = work / "media"
    folder.mkdir()
    path = folder / "云手.jpg"
    path.write_bytes(photo("green"))
    library = Library(work / "rag", folder)
    assert library.sync() == {"indexed": 1, "skipped": []}
    first = library.search("云手")[0]
    original = library.picture(first.id, first.frame)
    model = fake_qwen([])
    try:
        assert library.caption_index(model) == 1
        assert library.caption_index(model) == 0
        path.write_bytes(photo("red") + b" ")
        library.sync()
        assert library.picture(first.id, first.frame) != original
        assert library.caption_counts(model.identity) == {"total": 1, "ready": 0}
    finally:
        model.client.close()
    path.unlink()
    library.sync()
    assert not library.search("云手")
    data = photo("blue")
    library.upload_limits["practice"] = len(data) - 1
    with pytest.raises(UploadTooLarge):
        library.upload(io.BytesIO(data), "photo.jpg", "practice")
    assert (
        library.upload(io.BytesIO(data), "photo.jpg", "library")["scope"] == "library"
    )
