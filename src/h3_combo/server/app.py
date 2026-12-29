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
    models_router,
    system_router,
)
from h3_combo.server.routers.deployment import router as deployment_router
from h3_combo.server.state import build_container, schedule_startup_preloads

OPENAPI_TAGS: list[dict[str, str]] = [
    {"name": "系统状态", "description": "硬件探测、实时显存/内存遥测与匿名排队深度汇总。"},
    {"name": "模型与资源预算", "description": "共享底座去重预算、加载、层级切换与排空式安全卸载。"},
    {
        "name": "CUDA 加速配置",
        "description": "预编译 Hub 注意力核、量化、换页、跳步缓存与编译开关。",
    },
    {
        "name": "素材上传",
        "description": "上传参考图片、首尾帧、参考视频或参考音频，获取隔离的 asset_id。",
    },
    {"name": "任务提交", "description": "仅向已加载到内存/显存的模型派发任务，显存模型优先执行。"},
    {
        "name": "进度监控",
        "description": "按 job_id 轮询或通过 SSE 实时监控推理阶段、步数与排队位次。",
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
    """构建 MiniMax H3 全家桶加速套件的 FastAPI OpenAPI 服务。"""
    app_settings = settings or AppSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = build_container(app_settings)
        container.queue.cleanup_outputs()
        container.loader.start()
        container.queue.start()
        schedule_startup_preloads(container)
        container.log_store.append_message(
            level="INFO",
            logger_name="h3_combo.server",
            message=(
                f"H3-Combo 服务已启动（引擎={container.hardware.effective_engine.value}，"
                f"设备={container.hardware.device_name}，日志={container.log_store.log_file}）"
            ),
        )
        app.state.container = container
        try:
            yield
        finally:
            container.queue.stop()
            container.loader.stop()
            container.prefetcher.stop()
            container.prompt_llm.close()
            container.log_store.close()

    app = FastAPI(
        title="H3-Combo：MiniMax H3 视频与图像全能加速套件",
        version="0.1.57",
        description=(
            "面向 Google Colab CUDA 的零鉴权 FastAPI OpenAPI 推理引擎，集成 MiniMax-H3 全家桶"
            "（HyperFlow Flash 14B 极速视频、MiniMax-H3 Pro 33B 旗舰视频+立体声、"
            "MiniMax-H3-Image 33B 文生图与多图参考编辑）。"
            "支持共享 Qwen3-VL 底座去重预算、准入受控的显存优先队列、排空式安全卸载，"
            "以及严格按 job_id 隔离的 SSE 进度监控与产物下载。"
        ),
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # 先挂选择性 GZip，再挂 CORSMiddleware（Starlette 按后进先出执行，确保 CORS 位于最外层）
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
    app.include_router(models_router)
    app.include_router(assets_prompts_router)
    app.include_router(jobs_router)

    return app
