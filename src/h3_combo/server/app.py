from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from h3_combo.config import AppSettings
from h3_combo.server.routers import (
    assets_prompts_router,
    jobs_router,
    system_router,
)
from h3_combo.server.routers.deployment import router as deployment_router
from h3_combo.server.state import build_container

OPENAPI_TAGS: list[dict[str, str]] = [
    {"name": "系统状态", "description": "硬件探测、实时显存/内存遥测、Tela 会话释放与运行日志。"},
    {
        "name": "素材上传",
        "description": (
            "上传参考图片/视频或零上传复用已有产物，供 FL2VA、Ref2VA 与 Ideogram 4.6 使用。"
        ),
    },
    {
        "name": "任务提交",
        "description": "提交 Tela 视频（pi-H3 1.5 / AnyFlow 2.0）、H3-Image 与 Ideogram 4.6 任务。",
    },
    {
        "name": "进度监控",
        "description": "按 job_id 轮询或通过 SSE 实时监控推理进度与排队位次。",
    },
    {
        "name": "产物获取",
        "description": "严格凭 job_id 获取对应任务生成的 PNG 或 MP4，杜绝多用户混淆。",
    },
]


class _SelectiveGZipMiddleware:
    """仅对可压缩 HTML/JSON/文本启用 GZip，跳过 SSE 事件流与二进制媒体 Range 请求。"""

    def __init__(self, app: ASGIApp, minimum_size: int = 1000) -> None:
        self.app = app
        self._gzip = GZipMiddleware(app, minimum_size=minimum_size)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        if path.endswith("/events") or "/artifacts/" in path:
            await self.app(scope, receive, send)
            return
        headers = scope.get("headers", ())
        for key, _ in headers:
            if key.lower() == b"range":
                await self.app(scope, receive, send)
                return
        await self._gzip(scope, receive, send)


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """构建 H3-Combo 纯 Tela 推理引擎的 FastAPI OpenAPI 服务。"""
    app_settings = settings or AppSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = build_container(app_settings)
        container.queue.cleanup_outputs()
        container.queue.start()
        container.log_store.append_message(
            level="INFO",
            logger_name="h3_combo.server",
            message=(
                f"H3-Combo v0.5.1 服务已启动（引擎={container.hardware.effective_engine.value}，"
                f"设备={container.hardware.device_name}，日志={container.log_store.log_file}）"
            ),
        )
        app.state.container = container
        try:
            yield
        finally:
            container.queue.stop()
            container.prompt_llm.close()
            container.log_store.close()

    app = FastAPI(
        title="H3-Combo：纯 Tela 原生视频与图像创作引擎",
        version="0.5.1",
        description=(
            "面向 Google Colab CUDA 的零 PyTorch 纯 Tela 原生 C ABI 推理服务："
            "集成 MiniMax-H3 视频（文生 π-H3 1.5 / 首尾帧 FL2VA / 多图与视频参考 Ref2VA + "
            "AnyFlow 2.0 + Pika Flex + RelayVSR ×2 + 立体声）、"
            "MiniMax-H3-Image 16.82 MP 极速生图，以及 Ideogram 4.6 dev 排版与多图参考编辑。"
            "支持驻留会话热复用、严格按 job_id 隔离的 SSE 进度监控与产物下载。"
        ),
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(_SelectiveGZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "Content-Disposition",
            "Content-Length",
            "Content-Range",
            "Accept-Ranges",
        ],
        max_age=86400,
    )

    app.include_router(system_router)
    app.include_router(deployment_router)
    app.include_router(assets_prompts_router)
    app.include_router(jobs_router)

    return app
