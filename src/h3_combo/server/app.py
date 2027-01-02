from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from h3_combo import APP_VERSION
from h3_combo.config import AppSettings
from h3_combo.server.routers import (
    assets_prompts_router,
    batch_router,
    jobs_router,
    system_router,
)
from h3_combo.server.routers.deployment import router as deployment_router
from h3_combo.server.state import build_container

OPENAPI_TAGS: list[dict[str, str]] = [
    {
        "name": "系统状态",
        "description": (
            "硬件探测、实时显存/内存遥测、显存驻留模型、实时亲和队列视图（/system/queue）、"
            "提交前无副作用耗时预估（/system/queue/estimate）、权重预下载、"
            "Tela 热停泊释放、运行日志与 Agent 引导文档（/llms.txt）。"
        ),
    },
    {
        "name": "素材上传",
        "description": (
            "上传参考图片/视频/音频或零上传复用已有产物与归档参考素材，"
            "供 FL2VA、Ref2VA 与 Ideogram 4.6 使用。"
        ),
    },
    {
        "name": "任务提交",
        "description": (
            "提交视频（Tela H3 / Wan 2.2）与图像（FLUX 3 / Qwen 2.1 / Krea 2 / Ideogram 4.6）任务；"
            "全面支持 Dynamic Prompts（动态提示词）批量独立展开与可选 ONNX 透明背景抠图。"
        ),
    },
    {
        "name": "进度监控",
        "description": (
            "按 job_id 轮询或通过 SSE 实时监控推理进度、排队位次、多条件历史筛选与真删除。"
        ),
    },
    {
        "name": "产物获取",
        "description": (
            "凭 job_id 获取生成产物（PNG/MP4）、归档参考素材、"
            "按时间戳/类型筛选扁平产物（/artifacts）、单条/批量 ONNX 抠图"
            "（/jobs/batch-remove-background）与批量 ZIP 打包下载（/jobs/batch-zip）。"
        ),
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
                f"H3-Combo v{APP_VERSION} 服务已启动（"
                f"引擎={container.hardware.effective_engine.value}，"
                f"设备={container.hardware.device_name}，"
                f"日志={container.log_store.log_file}）"
            ),
        )
        app.state.container = container
        try:
            yield
        finally:
            container.queue.stop()
            container.rife.release()
            container.matting.release()
            container.prompt_llm.close()
            container.log_store.close()

    app = FastAPI(
        title="H3-Combo：纯 Tela 原生视频与图像创作引擎",
        version=APP_VERSION,
        description=(
            "面向 Google Colab CUDA 的零 PyTorch 纯 Tela 原生 C ABI 推理服务（项目仓库："
            "https://github.com/L-CodeSpace/h3-combo/ ）。\n\n"
            "> **AI Agent 快速接入**：直接读取 [`GET /llms.txt`](/llms.txt) 获取精简 Markdown"
            " 调用指南，读取 [`GET /tips.md`](/tips.md) 获取实测使用技巧与底层原因，"
            "读取 [`/openapi.json`](/openapi.json) 获取完整 Schema，"
            "或直接通过零额外依赖标准 MCP 服务 `h3-combo-mcp`（stdio JSON-RPC 2.0）接入。\n\n"
            "### 核心能力\n"
            "- **Tela 视频生成**（`POST /jobs/video/tela`，1～4 条批量；批量图生 "
            "`POST /jobs/batch-fl2va`，1～10 条）：支持文生视频 `t2v`"
            "（π-H3 1.5 / AnyFlow 2.0，支持 INT8 与 10.97 GiB W4A8 轻量秒切、DWD 与 Spark-Full）、"
            "首尾帧图生 `fl2va`（支持首尾同图循环）、多模态参考 `ref2va`"
            "（最多 8 张参考图 `<Picture 1..8>` + 4 段参考视频 `<Video 1..4>` + "
            "4 段参考音频 `<Audio 1..4>`，支持 AnyFlow 2.0 / Singularity V3 电影动感 / "
            "Singularity W4A8 INT4 轻量 / Pika Flex / 32kHz 立体声）与 "
            "`remake`（Viggle Remake INT4 6 步角色换人与视频编辑，无损保留源视频原声）；"
            "支持去噪步实时低清草图预览（`preview_data_url`）与 `tela_cancel` 步边界热取消止损"
            "（保留驻留显存权重），以及零 PyTorch ONNX GPU RIFE 4.25 Lite 一键 48fps 插帧"
            "（`POST /jobs/{job_id}/artifacts/{filename}/interpolate`）与独立原生超分 "
            "SeedVR2 3B/7B ×2 / RelayVSR ×2/×4"
            "（`POST /jobs/{job_id}/artifacts/{filename}/upscale`）。\n"
            "- **图像生成与编辑**（`POST /jobs/image/tela`，1～10 张批量）：支持 FLUX 3 Klein"
            "（默认免 Token 4-bit）、Qwen-Image 2.1 Turbo（原生 RGBA 与多图编辑）、Krea-2-Turbo"
            "（8 步写实文生图）与 Ideogram 4.6 dev（精准排版、1～4 图 `--snapback` 与遮罩重绘）。\n"
            "- **Dynamic Prompts（动态提示词）**：默认开启（`dynamic_prompts=true`），支持多行"
            " `{A|B|C}`、空分支 `{|发光}`、权重 `{3::A|1::B}`、多选与范围 `{2$$A|B|C}` / "
            "`{1-3$$、$$A|B|C}`、任意嵌套与转义（`\\{` `\\}` `\\|` `\\\\`）。模板最长 `16000` "
            "字符，单条展开后校验 `1..4000` 字符；批量生成逐条独立展开（`random` 批内去重 / "
            "`combinatorial` 顺序组合），`prompt_preview` 记录实际展开文本，"
            "`params_summary.dynamic_prompt_template` 保留原模板。\n"
            "- **零 PyTorch 透明通道 PNG 抠图与批量产物操作**：ONNX Runtime CPU/GPU 推理，"
            "支持 `ben2`（极速 213MB）与 `birefnet`（发丝精细 897MB）；"
            "生图可设 `remove_background=true` 自动附带透明 PNG（保留原图），支持单条去背景 "
            "`POST /jobs/{job_id}/artifacts/{filename}/remove-background`、批量去背景 "
            "`POST /jobs/batch-remove-background` 与批量 ZIP 打包下载 `POST /jobs/batch-zip`。\n"
            "- **结构化参数透传提示词润色（无硬编码 Skills）**：`POST /prompts/enhance` 直接将"
            "目标模型、模式、分辨率、步数、参考素材与配方以结构化 JSON 透传给润色模型，"
            "原生适配多模态参考图。\n"
            "- **参考素材归档、时间戳筛选与零上传复用**：`GET /artifacts` 与 `GET /jobs` 支持按"
            " `job_id`、`started_after`/`started_before`（Unix 秒/毫秒或 ISO-8601）、"
            "`media_type`（`image`/`video`）与 `q` 组合检索；`POST /assets/from-artifact` 支持"
            "复用产物或归档参考素材。\n"
            "- **多槽热停泊显存池、120s 亲和排队与持久化 EMA 预估**："
            "`GET /system/status` 返回 `queue.resident_model`（同家族直出免重载）与 "
            "`queue.estimated_queue_remaining_seconds`；`GET /system/models` 展示 10 个模型槽位"
            "的显存/内存热停泊/页缓存分布并支持空闲时一键 `warm_park` 预载至内存（约 3.5 秒秒切）；"
            "`GET /system/queue` 返回真实亲和执行顺位并自动脱敏其他用户隐私；"
            "`POST /system/queue/estimate` 提供提交前无副作用换模与排队预估；"
            "配合 `mincore(2)` 页缓存热度二阶亲和与 `timing_ema.json` 持久化耗时学习；"
            "`POST /system/tela/release` 支持热停泊归还显存（`mode=vram`）"
            "或彻底释放（`mode=full`）。\n\n"
            "### 身份隔离与请求头\n"
            "- **普通调用免登录**：不传 `X-H3-User-Id` 提交的任务归为公开产物"
            "（`owner_id=null`，所有访客可见且可删）；传入 `X-H3-User-Id` 则仅本人可见/可删。\n"
            "- **管理员密钥**：传入 `X-H3-Admin-Secret` 可查看/管理全部任务、采集资源并调用"
            "热更新接口（`POST /system/update`）。"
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
    app.include_router(batch_router)
    app.include_router(jobs_router)

    return app
