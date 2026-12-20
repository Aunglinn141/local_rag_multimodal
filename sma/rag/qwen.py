"""Qwen-VL chat completions for local Ollama or a configured compatible server."""

import base64
import hashlib
import json
import os
from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock

import httpx

from .contracts import FrameCaption
from .media import comparison_sheet
from .ollama import DEFAULT_ORIGIN, is_local_ollama, local_origin


class ModelError(RuntimeError):
    pass


class ModelOutputError(ModelError):
    """The service answered, but the requested result was incomplete."""


class ModelContextError(ModelError):
    """The model could not fit the supplied evidence in its context window."""


def picture_sheets(pictures, group_size):
    sheets = []
    for start in range(0, len(pictures), group_size):
        group = pictures[start:start + group_size]
        if len(group) == 1 and len(pictures) > 1:
            sheets.append(group[0])
            continue
        labels = "，".join(f"格{i} {label}" for i, (label, _) in enumerate(group, 1))
        sheets.append((labels, comparison_sheet([frame for _, frame in group])))
    return sheets


class QwenVL:
    def __init__(self, client=None):
        base = os.environ.get("SMA_QWEN_BASE_URL")
        if not base:
            base = f"{local_origin() or DEFAULT_ORIGIN}/v1"
        base = base.rstrip("/")
        self.model = os.environ.get("SMA_QWEN_MODEL", "qwen3-vl:4b")
        self.identity = f"{base}/{self.model}"
        key = os.environ.get("SMA_QWEN_API_KEY")
        local = is_local_ollama(httpx.URL(base + "/"))
        # The caption worker and chat share one local GPU with the pose service.
        local_limits = {"limits": httpx.Limits(max_connections=1)} if local else {}
        self.client = client or httpx.Client(
            base_url=base,
            timeout=httpx.Timeout(300 if local else 120, connect=4),
            trust_env=not local,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            **local_limits,
        )
        self.local_ollama = is_local_ollama(self.client.base_url)
        self._structured_calls = OrderedDict()
        self._cache_lock = Lock()

    def _ollama_payload(self):
        # Use the same runner and context size for preloading, captions, and chat.
        body = {
            "model": self.model,
            "stream": False,
            "keep_alive": -1,
            "options": {"temperature": 0},
        }
        if self.model.partition(":")[0] == "qwen3-vl":
            body["options"]["num_ctx"] = 8192
            body["think"] = False
        return body

    def warm_up(self):
        """Load the local model without generating a reply or adding a chat turn."""
        if self.local_ollama:
            url = self.client.base_url.join("/api/chat")
            data = self._post(url, {**self._ollama_payload(), "messages": []})
            if not isinstance(data, dict) or data.get("done") is not True:
                raise ModelOutputError("Ollama 未确认模型预热完成。")

    def _request(self, system, prompt, pictures, output):
        images = [
            (label, base64.b64encode(jpeg).decode("ascii")) for label, jpeg in pictures
        ]
        if self.local_ollama:
            url = self.client.base_url.join("/api/chat")
            body = self._ollama_payload()
            user = {"role": "user", "content": prompt}
            if images:
                labels = "\n".join(
                    f"{i}. {label}" for i, (label, _) in enumerate(images, 1)
                )
                user["content"] += "\n\n所附画面的顺序\n" + labels
                user["images"] = [data for _, data in images]
            if output is not None:
                body["format"] = output.model_json_schema()
        else:
            url = "chat/completions"
            body = {"model": self.model, "stream": False, "temperature": 0}
            content = [{"type": "text", "text": prompt}]
            for label, data in images:
                content.extend(
                    [
                        {"type": "text", "text": label},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + data},
                        },
                    ]
                )
            user = {"role": "user", "content": content}
            if output is not None:
                body["response_format"] = {"type": "json_object"}
                system += "\nJSON Schema\n" + json.dumps(
                    output.model_json_schema(), ensure_ascii=False
                )
        body["messages"] = [{"role": "system", "content": system}, user]
        if self.local_ollama and self.model == "qwen3-vl:4b":
            # This thinking renderer can still spend the whole budget before the final
            # response with think=False. Prefill its empty, closed thinking block.
            body["messages"].append(
                {"role": "assistant", "content": "<think>\n\n</think>\n\n"}
            )
        return url, body

    def chat(self, system, prompt, pictures=(), *, output=None, max_tokens=1024):
        if not self.local_ollama or output is None:
            return self._generate(system, prompt, pictures, output, max_tokens)
        # Include the actual evidence, in order. A changed crop, retrieved
        # passage, question, or output schema must get a new inference.
        pictures = tuple(pictures)
        key = (self.model, output, max_tokens, hashlib.sha256(system.encode()).digest(),
               hashlib.sha256(prompt.encode()).digest(),
               tuple((label, hashlib.sha256(data).digest()) for label, data in pictures))
        with self._cache_lock:
            call = self._structured_calls.get(key)
            owner = call is None
            if owner:
                call = Future()
                self._structured_calls[key] = call
                if len(self._structured_calls) > 96:
                    self._structured_calls.popitem(last=False)
            else:
                self._structured_calls.move_to_end(key)
        if owner:
            try:
                result = self._generate(system, prompt, pictures, output, max_tokens)
            except BaseException as exc:
                with self._cache_lock:
                    if self._structured_calls.get(key) is call:
                        del self._structured_calls[key]
                call.set_exception(exc)
                raise
            call.set_result(result)
        return call.result().model_copy(deep=True)

    def _generate(self, system, prompt, pictures, output, max_tokens):
        pictures = tuple(pictures)
        local_visual = self.local_ollama and self.model.partition(":")[0] == "qwen3-vl" and bool(pictures)
        packed = picture_sheets(pictures, 4) if local_visual and len(pictures) > 4 else pictures
        url, body = self._request(system, prompt, packed, output)
        retried_context = False
        try:
            for limit in (max_tokens, max_tokens * 2):
                if self.local_ollama:
                    body["options"]["num_predict"] = limit
                else:
                    body["max_tokens"] = limit
                try:
                    data = self._post(url, body)
                except ModelContextError:
                    if not local_visual or retried_context:
                        raise
                    retried_context = True
                    url, body = self._request(system, prompt, picture_sheets(pictures, len(pictures)), output)
                    body["options"]["num_predict"] = limit
                    data = self._post(url, body)
                choice = data if self.local_ollama else data["choices"][0]
                reason = choice.get(
                    "done_reason" if self.local_ollama else "finish_reason"
                )
                answer = choice["message"].get("content")
                if not isinstance(answer, str) or not answer.strip():
                    if reason == "length":
                        continue
                    raise ModelOutputError("Qwen-VL 已响应，但没有返回答复正文。")
                if output is None:
                    if reason != "length":
                        return answer.strip()
                else:
                    try:
                        return output.model_validate_json(answer)
                    except ValueError as exc:
                        if reason != "length":
                            raise ModelOutputError(
                                "Qwen-VL 返回的结果缺少所需字段或字段格式不正确。"
                            ) from exc
            raise ModelOutputError("Qwen-VL 两次达到输出上限，未生成完整答复。")
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise ModelOutputError("Qwen-VL 接口未返回有效的聊天答复。") from exc

    def _post(self, url, body):
        try:
            response = self.client.post(url, json=body)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.casefold()
            if exc.response.status_code == 400 and "context" in detail and any(
                word in detail for word in ("exceed", "too long", "context_length_exceeded")
            ):
                raise ModelContextError("本次提交的画面和文字超过了模型的上下文容量。") from exc
            if exc.response.status_code == 404:
                # Ollama names the missing model in its 404 chat response.
                if (
                    f"model '{self.model}' not found".casefold()
                    in exc.response.text.casefold()
                ):
                    if self.local_ollama:
                        raise ModelError(
                            f"已连接到本机 Ollama。请在终端运行 ollama pull {self.model}，"
                            "下载完成后重新提问。"
                        ) from exc
                    raise ModelError(
                        f"已连接到模型服务。请先安装或启用视觉模型 {self.model}。"
                    ) from exc
                raise ModelError(
                    f"Qwen-VL 服务未找到模型或接口，请检查 {self.model} 和服务地址"
                ) from exc
            raise ModelError(
                f"Qwen-VL 服务返回 HTTP {exc.response.status_code}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ModelError("无法连接 Qwen-VL 或推理超时，请检查本机模型服务") from exc
        except ValueError as exc:
            raise ModelOutputError("Qwen-VL 接口未返回有效的 JSON。") from exc

    def caption(self, image):
        value = self.chat(
            "为太极检索资料编写中英双语视觉索引。只写画面中可见的人数、姿态、手脚位置和环境。"
            "不要猜招式，不要评分。返回 JSON 对象，caption.zh 写中文描述，caption.en 写相同意思的英文，"
            "relevant 为布尔值，仅当明确和太极练习无关时设为 false。",
            "描述这张资料画面。",
            [("资料画面", image)],
            output=FrameCaption,
        )
        return value.caption[:700], value.relevant
