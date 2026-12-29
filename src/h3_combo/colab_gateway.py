"""Colab 固定入口。管理请求不经过 GPU 进程，其余请求通过私有 Unix socket 流式转发。"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.types import Receive, Scope, Send

from h3_combo.config import AppSettings
from h3_combo.server.routers.deployment import router
from h3_combo.supervisor import Supervisor

_HOP = {
    b"connection",
    b"transfer-encoding",
    b"keep-alive",
    b"upgrade",
    b"te",
    b"trailer",
    b"proxy-authenticate",
    b"proxy-authorization",
}


class WorkerProxy:
    def __init__(self, app: FastAPI) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await send({"type": "websocket.close"})
            return
        control: Supervisor = self.app.state.supervisor
        write = scope["method"] not in {"GET", "HEAD", "OPTIONS"}
        # 与管理员路由同一个事件循环。检查、计数之间没有 await，避免排空与入队竞态。
        if (write and control.state.busy) or control.state.phase in (
            "starting",
            "switching",
            "recovering",
            "unavailable",
        ):
            await JSONResponse({"detail": "服务正在切换或不可用，请稍后重试。"}, 503)(
                scope, receive, send
            )
            return
        if write:
            control.inflight += 1
        try:
            request = Request(scope, receive)
            url = httpx.URL("http://worker").copy_with(
                raw_path=scope["raw_path"]
                + (b"?" + scope["query_string"] if scope["query_string"] else b"")
            )
            headers = [(k, v) for k, v in scope["headers"] if k.lower() not in _HOP]
            upstream = httpx.Request(
                scope["method"], url, headers=headers, content=request.stream()
            )
            try:
                response = await control.client.send(upstream, stream=True)
            except httpx.TransportError:
                await JSONResponse({"detail": "推理进程暂时不可用。"}, 503)(scope, receive, send)
                return
            try:
                stream = StreamingResponse(response.aiter_raw(), status_code=response.status_code)
                stream.raw_headers = [
                    (k, v) for k, v in response.headers.raw if k.lower() not in _HOP
                ]
                await stream(scope, receive, send)
            finally:
                await response.aclose()
        finally:
            if write:
                control.inflight -= 1


def gateway(settings: AppSettings, directory: Path) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        transport = httpx.AsyncHTTPTransport(uds=str(directory / "worker.sock"), trust_env=False)
        async with httpx.AsyncClient(
            base_url="http://worker",
            transport=transport,
            timeout=None,
            trust_env=False,
        ) as client:
            control = Supervisor(Path.cwd(), directory, client)
            app.state.supervisor = control
            app.state.admin_secret = settings.admin_secret
            try:
                await control.launch(control.root, control.state.commit)
                control.publish("ready")
                yield
            finally:
                if control.task:
                    control.task.cancel()
                    with suppress(asyncio.CancelledError):
                        await control.task
                await control.stop(force=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(router)
    app.mount("/", WorkerProxy(app))
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    config = AppSettings()
    uvicorn.run(
        gateway(config, Path(os.environ["H3_CONTROL_DIR"])),
        host=config.host,
        port=config.port,
        timeout_graceful_shutdown=5,
        access_log=False,
    )
