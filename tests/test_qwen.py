import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pytest
from PIL import Image

from sma.rag.contracts import RouteDecision
from sma.rag.media import jpeg
from sma.rag.qwen import ModelError, ModelOutputError, QwenVL


def test_visual_context_overflow_keeps_all_labelled_frames_and_the_warm_runner(monkeypatch):
    monkeypatch.setenv("SMA_QWEN_MODEL", "qwen3-vl:4b")
    requests = []
    def complete(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return httpx.Response(400, json={"error": "request (8192 tokens) exceeds the available context size (8192 tokens)"})
        return httpx.Response(200, json={"done_reason": "stop", "message": {"content": '{"action":"finish","query":""}'}})
    with httpx.Client(base_url="http://127.0.0.1:11434/v1", transport=httpx.MockTransport(complete)) as client:
        pictures = [(f"frame-{i}", jpeg(Image.new("RGB", (64, 48), color=(i*20, 40, 0)))) for i in range(6)]
        assert QwenVL(client).chat("观察画面", "在做什么？", pictures, output=RouteDecision).action == "finish"
    assert [len(b["messages"][1]["images"]) for b in requests] == [2, 1]
    for body in requests:
        assert body["options"]["num_ctx"] == 8192 and body["keep_alive"] == -1
        assert all(label in body["messages"][1]["content"] for label, _ in pictures)


def test_repeated_visual_requests_share_only_successful_identical_inference(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    entered, release = Event(), Event()
    calls = []

    def complete(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503)
        entered.set()
        assert release.wait(4)
        return httpx.Response(200, json={"done_reason":"stop", "message":{"content":'{"action":"retrieve","query":"云手"}'}})

    with httpx.Client(base_url="http://127.0.0.1:11434/v1", transport=httpx.MockTransport(complete)) as client:
        model = QwenVL(client)
        def ask(evidence="同一份资料", frame=b"first"):
            return model.chat("对照图像", evidence, [("指定画面", frame)], output=RouteDecision)
        with pytest.raises(ModelError):
            ask()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(ask)
            assert entered.wait(4)
            second = pool.submit(ask)
            release.set()
            assert first.result() == second.result()
        first.result().query = "edited"
        assert ask().query == "云手" and len(calls) == 2
        ask("另一份资料")
        ask(frame=b"replacement")
        assert len(calls) == 4


def test_ollama_retries_truncated_output_with_room_for_images_and_answer(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("SMA_QWEN_MODEL", raising=False)
    requests = []

    def complete(request):
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            message = {"content": "", "thinking": "private reasoning"}
            return httpx.Response(
                200, json={"done_reason": "length", "message": message}
            )
        return httpx.Response(
            200,
            json={
                "done_reason": "stop",
                "message": {"content": '{"action":"retrieve","query":"云手"}'},
            },
        )

    with httpx.Client(
        base_url="http://127.0.0.1:11434/v1", transport=httpx.MockTransport(complete)
    ) as client:
        result = QwenVL(client).chat("选择工具", "云手", output=RouteDecision)
    assert result == RouteDecision(action="retrieve", query="云手")
    first, second = requests
    assert first["keep_alive"] == second["keep_alive"] == -1
    assert first["think"] is False
    assert first["messages"][-1] == {
        "role": "assistant",
        "content": "<think>\n\n</think>\n\n",
    }
    assert first["format"]["required"] == ["action", "query"]
    assert first["options"]["num_ctx"] > 4096
    assert second["options"]["num_predict"] > first["options"]["num_predict"]


def test_separate_caption_translations_remain_searchable():
    def complete(request):
        assert request.url.path == "/v1/chat/completions"
        assert "keep_alive" not in json.loads(request.content)
        content = json.dumps(
            {
                "caption": {"zh": "抬起双手。", "en": "Both hands raised."},
                "relevant": True,
            }
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    with httpx.Client(
        base_url="http://qwen.test/v1", transport=httpx.MockTransport(complete)
    ) as client:
        model = QwenVL(client)
        model.warm_up()
        assert model.caption(b"test") == (
            "抬起双手。 Both hands raised.",
            True,
        )


def test_native_caption_keeps_complete_json_at_the_token_limit(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    calls = []

    def complete(request):
        body = json.loads(request.content)
        calls.append(body)
        assert body["keep_alive"] == -1
        assert body["messages"][1]["images"] == ["dGVzdA=="]
        assert "资料画面" in body["messages"][1]["content"]
        assert body["format"]["$defs"]["CaptionTranslations"]["required"] == [
            "zh",
            "en",
        ]
        answer = {"caption": {"zh": "抬手。", "en": "Hands raised."}, "relevant": True}
        return httpx.Response(
            200,
            json={"done_reason": "length", "message": {"content": json.dumps(answer)}},
        )

    with httpx.Client(
        base_url="http://127.0.0.1:11434/v1", transport=httpx.MockTransport(complete)
    ) as client:
        assert QwenVL(client).caption(b"test") == ("抬手。 Hands raised.", True)
    assert len(calls) == 1


def test_reasoning_alone_is_never_displayed_as_an_answer():
    def complete(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "",
                            "reasoning_content": "private reasoning",
                        },
                    }
                ]
            },
        )

    with httpx.Client(
        base_url="http://qwen.test/v1", transport=httpx.MockTransport(complete)
    ) as client:
        with pytest.raises(ModelOutputError, match="没有返回答复正文"):
            QwenVL(client).chat("如实回答", "描述这张图片")
