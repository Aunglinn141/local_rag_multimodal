from contextlib import aclosing

import anyio
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse


async def receive_file(request, limit, consume, *args):
    """Pull the raw body into a synchronous consumer with disk backpressure."""
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/octet-stream":
        raise HTTPException(415, "请使用 application/octet-stream 发送文件内容")
    length = request.headers.get("content-length")
    if length is not None and (not length.isascii() or not length.isdecimal()):
        raise HTTPException(400, "无效的上传长度")
    expected = int(length) if length is not None else None
    too_large = f"单个文件最大为 {limit:,} 字节"
    if expected is not None and expected > limit:
        raise HTTPException(413, too_large)

    async with aclosing(request.stream()) as body:
        def chunks():
            size = 0
            while chunk := anyio.from_thread.run(anext, body, b""):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, too_large)
                yield chunk
            if expected is not None and size != expected:
                raise HTTPException(400, "上传长度与收到的文件大小不一致")

        try:
            return await anyio.to_thread.run_sync(consume, chunks(), *args)
        except ClientDisconnect as exc:
            raise HTTPException(400, "上传已中断") from exc
        except MultiPartException as exc:
            raise HTTPException(413, too_large) from exc


class UploadLimit:
    """Limit multipart bodies before spooling, including chunked requests."""

    def __init__(self, app, limit, detail):
        self.app, self.limit, self.detail = app, limit, detail

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        maximum = self.limit()
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > maximum:
            return await JSONResponse({"detail": self.detail}, status_code=413)(
                scope, receive, send
            )
        count = 0

        async def limited():
            nonlocal count
            message = await receive()
            count += len(message.get("body", b""))
            if count > maximum:
                raise MultiPartException(self.detail)
            return message

        async def send_response(message):
            if message["type"] == "http.response.start" and count > maximum:
                message = {**message, "status": 413}
            await send(message)

        return await self.app(scope, limited, send_response)
