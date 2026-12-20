"""Offline retrieval contracts. Never fetch weights in tests."""

import json
from contextlib import closing
from unittest.mock import Mock

import pytest

pytest.importorskip("langgraph.graph")
from sma.rag import reranker
from sma.rag.agent import build_agent
from sma.rag.contracts import Question
from sma.rag.course_graph import CourseGraph, sequence_answer
from sma.rag.courseware import CoursePage
from sma.rag.export_graph import export
from sma.rag.knowledge_answer import library_evidence
from sma.rag.library import Library
from sma.rag.text_library import TextPassage


def slide(page, heading, body, course="a"):
    return CoursePage(course, "课件", "课件.pptx", page, heading, body, None, None)


@pytest.fixture
def catalog():
    return [
        slide(22, "九：单鞭", "转体运臂"),
        slide(23, "九：单鞭", "弓步推掌"),
        slide(24, "十：云手", "重心左移"),
        slide(25, "十：云手", "右云开步"),
        slide(27, "十一：单鞭", "重心右移，勾手"),
        slide(28, "十二：高探马", "跟步翻手"),
        slide(29, "口令", "云手"),
    ]


@pytest.fixture
def library(work, monkeypatch, catalog):
    monkeypatch.setenv("SMA_RAG_RERANKER", "off")
    monkeypatch.setenv("SMA_RAG_GRAPH", "1")
    lib = Library(work / "data", work)
    lib.course_graph = CourseGraph(catalog)
    monkeypatch.setattr(lib.courseware, "pages", lambda: catalog)
    return lib


@pytest.mark.parametrize("query,expected", [
    ("云手前后分别是什么动作？", [22, 27]),
    ("第一次单鞭的下一式", [24]),
    ("第二次单鞭的下一式", [28]),
    ("第十一式的上一式是什么？", [24]),
    ("单鞭下一式是什么？", [24, 28]),
])
def test_sequence(library, query, expected):
    hits = library.search(query)
    assert [s.page for s in hits] == expected
    assert all(s.sequence_fact and s.graph_relation == s.public()["graph_relation"] for s in hits)
    answer = sequence_answer(query, hits)
    for i, s in enumerate(hits, 1):
        assert f"{s.graph_relation}[{i}]" in answer


def test_graph_keeps_position_and_original_source(library):
    library.text_library = Mock()
    hits = library.search("云手之后的单鞭怎么做？")
    assert [s.page for s in hits] == [27] and not hits[0].sequence_fact
    assert "第11式单鞭" in hits[0].graph_relation
    assert not sequence_answer("云手之后的单鞭怎么做？", hits)
    assert {s.page for s in library.search("云手前后的单鞭有什么区别？")} == {22, 23, 27}
    hits = library.search("哪些招式提及重心？")
    assert {s.page for s in hits} == {24, 27}
    proof, _ = library_evidence(library, hits, "重心")
    assert all("提及重心" in r["graph_relation"] and "重心" in r["text"] for r in proof)
    assert {s.page for s in library.search("云手和单鞭的区别", limit=3)} == {22, 24, 27}
    library.text_library.search.assert_not_called()
    library.text_library = None
    assert [s.page for s in library.search("只看第25页，云手重心")] == [25]
    assert [s.page for s in library.search("云手的重心前后移动吗？")] == [24]
    library.graph_enabled = False
    assert all(not s.graph_relation for s in library.search("云手的下一式"))


def test_direct_evidence_beats_a_high_scoring_preparatory_page():
    graph = CourseGraph([slide(29, "十三：右蹬脚", "穿手上步"), slide(30, "十三：右蹬脚", "脚尖上勾")])
    ranker = Mock()
    ranker.rank.side_effect = lambda question, items, render: sorted(items)
    hits = graph.search("右蹬脚时脚尖怎么放，双手如何配合？", [], 5, ranker)
    assert [s.page for s in hits] == [30, 29]


def test_no_edges_across_missing_lessons_or_decks(catalog):
    graph = CourseGraph([catalog[0], catalog[4], slide(3, "十：云手", "收步", course="b")])
    assert not graph.search("云手的上一式是什么？", [], 8, None)
    assert graph.status()["steps"] == 3


def test_agent_answers_from_numbered_slides(library):
    model = Mock()
    request = Question(question="第二次单鞭的下一式是什么？")
    result = build_agent(library, model, Mock()).invoke({"request": request, "tools": []})
    assert result["answer"] == "第11式单鞭的下一式是第12式高探马[1]。"
    assert result["tools"] == ["retrieve"]
    model.chat.assert_not_called()


def test_rerank_before_cutoff_and_keep_citations(library, monkeypatch):
    monkeypatch.setenv("SMA_RAG_RERANKER", "cpu")
    monkeypatch.setattr(reranker, "checkpoint", lambda: "local")
    model = Mock()
    model.scores.return_value = [-1, -1, 5]
    monkeypatch.setattr(reranker, "load", lambda *args: model)
    library.reranker = reranker.Reranker()
    library.text_library = Mock()
    passages = [TextPassage(str(i), "书", i, i, f"文本{i}") for i in range(3)]
    library.text_library.search.return_value = passages
    hits = library.search("文献 太极拳", limit=2)
    assert hits == [passages[2], passages[0]]
    assert hits[0].public()["url"].endswith("/2")
    library.text_library.search.assert_called_once_with("文献 太极拳", 24)
    assert library.reranker.status()["state"] == "ready"
    model.scores.return_value = [2, 4, 5, 1, 0]
    hits = library.search("课件 云手和单鞭的区别", limit=3)
    assert [s.page for s in hits] == [27, 24, 22]


@pytest.mark.parametrize("failure", [RuntimeError("unavailable"), [1, float("nan")], [1]])
def test_broken_reranker_retains_rrf_order(monkeypatch, failure):
    monkeypatch.setenv("SMA_RAG_RERANKER", "cpu")
    monkeypatch.setattr(reranker, "checkpoint", lambda: "local")
    model = Mock()
    if isinstance(failure, Exception):
        model.scores.side_effect = failure
    else:
        model.scores.return_value = failure
    monkeypatch.setattr(reranker, "load", lambda *args: model)
    ranker = reranker.Reranker()
    for _ in range(2):
        assert ranker.rank("问题", ["甲", "乙"], str) == ["甲", "乙"]
    assert model.scores.call_count == 1
    assert ranker.status()["state"] == "failed"


def test_export_uses_only_courses_and_escapes_script(library, work):
    with closing(library.connect()) as db, db:
        db.execute("INSERT INTO course VALUES('a','x.pptx','课件','digest')")
        db.execute("INSERT INTO course_page VALUES('a',1,'十：云手','</script><script>unsafe()')")
        db.execute("INSERT INTO asset VALUES('p','practice','private.jpg','image','x','.jpg')")
    path = work / "graph.html"
    counts = export(library.db, path)
    text = path.read_text("utf-8")
    assert "private.jpg" not in text and "<script>unsafe" not in text
    data = json.loads(text.split('id="data">')[1].split("</script>")[0])
    assert (len(data["nodes"]), len(data["edges"])) == counts == (4, 3)
    assert data["nodes"]["a/page/1"]["body"].startswith("</script>")
