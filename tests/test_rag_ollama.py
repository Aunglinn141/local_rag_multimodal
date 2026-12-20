import json
import sys
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from sma.rag import ollama
from sma.rag.api import create_app
from sma.rag.library import Library
from sma.rag.qwen import ModelError, QwenVL


@pytest.fixture
def local_model(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11519")
    monkeypatch.delenv("SMA_QWEN_BASE_URL", raising=False)
    monkeypatch.delenv("SMA_QWEN_MODEL", raising=False)
    model = QwenVL()
    try:
        yield model
    finally:
        model.client.close()


def mock_tags(monkeypatch, handler):
    client = httpx.Client
    monkeypatch.setattr(
        ollama.httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
    )


@pytest.mark.parametrize("cold_start", [True, False])
def test_local_model_service_starts_once_and_is_reused(
    cold_start, work, local_model, monkeypatch, capsys
):
    assert local_model.model == "qwen3-vl:4b"
    assert str(local_model.client.base_url) == "http://127.0.0.1:11519/v1/"
    launch = Mock()
    monkeypatch.setattr(ollama.shutil, "which", lambda _: "ollama")
    monkeypatch.setattr(ollama.subprocess, "Popen", launch)

    def tags(request):
        assert str(request.url) == "http://127.0.0.1:11519/api/tags"
        if cold_start and not launch.called:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={"models": []})

    mock_tags(monkeypatch, tags)
    for _ in range(2):
        ollama.ensure_local_ollama(
            local_model.client.base_url, local_model.model, work / "ollama.log"
        )
    if cold_start:
        launch.assert_called_once()
        assert launch.call_args.args[0] == ["ollama", "serve"]
        assert launch.call_args.kwargs["env"]["OLLAMA_HOST"].rstrip("/") == (
            "http://127.0.0.1:11519"
        )
    else:
        launch.assert_not_called()
    assert "ollama pull qwen3-vl:4b" in capsys.readouterr().out


def test_listening_daemon_can_finish_warming_up(local_model, work, monkeypatch, capsys):
    replies = iter(
        [
            httpx.ReadTimeout("starting"),
            httpx.Response(503),
            httpx.Response(200, json={"models": [{"name": "qwen3-vl:4b"}]}),
        ]
    )

    def warming(request):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    mock_tags(monkeypatch, warming)
    launch = Mock(side_effect=AssertionError("Ollama is already starting"))
    monkeypatch.setattr(ollama, "_start_server", launch)
    ollama.ensure_local_ollama(
        local_model.client.base_url, local_model.model, work / "ollama.log"
    )
    launch.assert_not_called()
    output = capsys.readouterr().out
    assert "已连接到正在运行的 Ollama" in output and "ollama pull" not in output


def test_early_daemon_exit_allows_offline_startup(
    local_model, work, monkeypatch, capsys
):
    def refused(request):
        raise httpx.ConnectError("connection refused", request=request)

    mock_tags(monkeypatch, refused)
    process = Mock()
    process.poll.return_value = 1
    monkeypatch.setattr(ollama, "_start_server", lambda *args: process)
    ollama.ensure_local_ollama(
        local_model.client.base_url, local_model.model, work / "ollama.log"
    )
    assert "离线" in capsys.readouterr().out


def test_missing_local_model_names_the_requested_download(local_model):
    def missing(request):
        assert request.url.path == "/api/chat"
        assert json.loads(request.content)["model"] == "qwen3-vl:4b"
        return httpx.Response(
            404, json={"error": "model 'qwen3-vl:4b' not found"}
        )

    with httpx.Client(
        base_url=local_model.client.base_url, transport=httpx.MockTransport(missing)
    ) as client:
        with pytest.raises(ModelError, match="ollama pull qwen3-vl:4b"):
            QwenVL(client).chat("描述可见的动作", "手在哪里")


@pytest.mark.parametrize("available_at_start", [True, False])
def test_app_preloads_local_runner_once_before_questions(local_model, work, available_at_start):
    corpus = work / "corpus"
    corpus.mkdir()
    library = Library(work / "rag", corpus)
    calls = []

    def respond(request):
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        calls.append(body)
        if not body["messages"]:
            if not available_at_start:
                raise httpx.ConnectError("temporarily offline", request=request)
            return httpx.Response(200, json={"done": True, "done_reason": "load", "message": {"content": ""}})
        route = json.dumps({"action": "retrieve", "query": "云手"})
        return httpx.Response(200, json={"done": True, "message": {"content": route}})

    model = QwenVL(httpx.Client(base_url=local_model.client.base_url, transport=httpx.MockTransport(respond)))
    with TestClient(create_app(library, model)) as app:
        assert len(calls) == 1 and calls[0]["messages"] == []
        assert app.get("/api/rag/status").is_success
        for question in ("云手怎么练？", "左蹬脚怎么练？"):
            reply = app.post("/api/rag/ask", json={"question": question})
            assert reply.is_success and reply.json()["tools"] == ["retrieve"]
            assert not reply.json()["model_error"]

    preload, *questions = calls
    assert len(questions) == 2 and all(body["messages"] for body in questions)
    assert all(body["model"] == model.model and body["keep_alive"] == -1 for body in calls)
    assert "num_predict" not in preload["options"] and "format" not in preload
    assert all(body["options"]["num_ctx"] == preload["options"]["num_ctx"] == 8192 for body in questions)


def test_offline_index_skips_model_service(work, monkeypatch):
    from sma.rag import __main__ as cli

    monkeypatch.setattr(
        sys,
        "argv",
        ["rag", "index", "--data", str(work / "data"), "--corpus", str(work)],
    )
    launch = Mock(side_effect=AssertionError("offline index started Ollama"))
    monkeypatch.setattr(cli, "ensure_local_ollama", launch)
    cli.main()
    launch.assert_not_called()


@pytest.mark.parametrize("url", ["https://vl.example/v1", "http://127.0.0.1:8000/v1"])
def test_custom_model_service_bypasses_local_daemon(url, work, monkeypatch):
    monkeypatch.setenv("SMA_QWEN_BASE_URL", url)
    monkeypatch.setenv("SMA_QWEN_MODEL", "other-vl")
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    model = QwenVL()
    try:
        assert model.model == "other-vl" and str(model.client.base_url) == url + "/"
        probe = Mock(side_effect=AssertionError("unexpected local service probe"))
        monkeypatch.setattr(ollama.httpx, "Client", probe)
        ollama.ensure_local_ollama(
            model.client.base_url, model.model, work / "ollama.log"
        )
        probe.assert_not_called()
    finally:
        model.client.close()
