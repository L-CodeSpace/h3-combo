from __future__ import annotations

import os
import subprocess
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import psutil
from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sse_starlette.sse import EventSourceResponse

from h3_combo import APP_VERSION
from h3_combo.benchmark_recipes import (
    DEFAULT_IMAGE_RECIPE,
    DEFAULT_TELA,
    REF2VA_DEFAULT,
    VIGGLE_SWAP_DEFAULT,
    ImageRecipe,
    VideoRecipe,
)
from h3_combo.catalog import FeatureId
from h3_combo.config import device_used_mib, sample_live_memory
from h3_combo.deployment import current_commit
from h3_combo.scheduler import JobStatus, ModelResidencyResponse
from h3_combo.scheduler.eta import TransitionKind
from h3_combo.server.deps import (
    ClientIdentityDep,
    ContainerDep,
    model_admission,
    require_admin_when_configured,
)
from h3_combo.server.log_store import LogQueryResponse
from h3_combo.server.schemas import (
    ServerActivitySnapshot,
    SystemStatusResponse,
    TelaReleaseRequest,
    TelaReleaseResponse,
    TelaWeightPrefetchRequest,
    TelaWeightsStatusResponse,
)

WEB_DIR = Path(__file__).resolve().parent.parent.parent / "web"
LLMS_MD_PATH = Path(__file__).resolve().parent.parent / "llms.md"
TIPS_MD_PATH = Path(__file__).resolve().parent.parent / "tips.md"
REDOC_V3_JS_URL = "https://cdn.redoc.ly/redoc/v3.x/bundles/redoc.standalone.js"

router = APIRouter()


_STARTED = datetime.now(UTC)
_COMMIT = current_commit(Path.cwd()) if os.getenv("H3_SERVICE_SOCKET") else None


class Version(BaseModel):
    commit: str | None
    started_at: datetime
    busy: bool


class ResourceSnapshot(BaseModel):
    sampled_at: datetime
    worker_pid: int
    worker_rss_mib: float
    children_rss_mib: dict[int, float]
    host_available_mib: int
    device_used_mib: int | None
    warnings: list[str]


class QueueItemView(BaseModel):
    """实时队列中单条运行中或排队任务的脱敏视图。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str
    feature_id: FeatureId
    display_name: str
    prompt_preview: str
    status: JobStatus
    queue_position: int | None
    queue_wait_seconds: float | None
    estimated_load_seconds: float | None
    eta_seconds: float | None
    missing_weights_gib: float | None
    owner_id: str | None
    is_mine: bool
    can_cancel: bool


class LiveQueueResponse(BaseModel):
    """按真实亲和执行顺序返回的实时队列视图。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    estimated_queue_remaining_seconds: float | None
    running: QueueItemView | None
    queued: list[QueueItemView]


class QueueEstimateRequest(BaseModel):
    """提交前无副作用耗时与换模预估请求体。"""

    model_config = ConfigDict(extra="forbid")

    tab: Literal["image_tela", "tela"]
    recipe: dict[str, Any] | None = None
    video_mode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None = None
    width: int = Field(default=1024, ge=0, le=8192)
    height: int = Field(default=1024, ge=0, le=8192)
    duration_sec: float = Field(default=5.0, ge=0.5, le=60.0)
    steps: int | None = Field(default=None, ge=1, le=64)
    count: int = Field(default=1, ge=1, le=10)
    remove_background: bool = False
    matting_model: Literal["ben2", "birefnet"] = "ben2"


class QueueEstimateResponse(BaseModel):
    """提交前无副作用耗时与换模预估结果。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    will_switch_model: bool
    transition: TransitionKind
    queue_position: int
    queue_wait_seconds: float
    estimated_load_seconds: float
    estimated_infer_seconds: float
    eta_seconds: float
    missing_weights_gib: float | None
    summary: str


def _format_duration_zh(seconds: float) -> str:
    secs = max(1, round(seconds))
    if secs < 60:
        return f"{secs} 秒"
    mins, rem = divmod(secs, 60)
    if rem == 0:
        return f"{mins} 分钟"
    return f"{mins} 分 {rem} 秒"


def _build_estimate_summary(
    *,
    transition: TransitionKind,
    load_s: float,
    wait_s: float,
    eta_s: float,
    missing_gib: float | None,
) -> str:
    if transition == "reuse":
        prefix = "免换模"
    elif transition == "park_resume":
        prefix = f"热恢复 (+约 {max(1, round(load_s))}s)"
    elif transition == "lora_switch":
        prefix = f"切适配器 (+约 {max(1, round(load_s))}s)"
    elif transition == "cold_diffusers":
        prefix = f"隔离 Diffusers 载入 (+约 {max(1, round(load_s))}s)"
    else:
        prefix = f"需切模 (+约 {max(1, round(load_s))}s)"

    if wait_s >= 1.0:
        body = (
            f"{prefix} · 预计排队 {_format_duration_zh(wait_s)} · 共约 {_format_duration_zh(eta_s)}"
        )
    else:
        body = f"{prefix} · 预计约 {_format_duration_zh(eta_s)}"

    if missing_gib is not None and missing_gib > 0.01:
        body += f" · 需下载 {missing_gib:.1f} GiB"
    return body


@router.get(
    "/system/queue",
    response_model=LiveQueueResponse,
    operation_id="getLiveQueue",
    summary="查看实时队列（按真实亲和执行顺位排列，并按用户身份脱敏）",
    tags=["系统状态"],
)
def get_live_queue(
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> LiveQueueResponse:
    raw = container.queue.get_live_queue_view(
        viewer_user_id=identity.user_id,
        is_admin=identity.is_admin,
    )
    return LiveQueueResponse.model_validate(raw)


@router.post(
    "/system/queue/estimate",
    response_model=QueueEstimateResponse,
    operation_id="estimateSubmission",
    summary="提交前无副作用预估换模开销、排队顺位与完成时间",
    tags=["系统状态"],
)
def estimate_submission(
    body: QueueEstimateRequest,
    container: ContainerDep,
) -> QueueEstimateResponse:
    recipe: ImageRecipe | VideoRecipe
    try:
        if body.tab == "image_tela":
            recipe = (
                ImageRecipe.model_validate(body.recipe)
                if body.recipe is not None
                else DEFAULT_IMAGE_RECIPE
            )
        else:
            if body.recipe is not None:
                recipe = VideoRecipe.model_validate(body.recipe)
            elif body.video_mode == "remake":
                recipe = VIGGLE_SWAP_DEFAULT
            else:
                recipe = REF2VA_DEFAULT if body.video_mode == "ref2va" else DEFAULT_TELA
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"配方参数无效：{exc}",
        ) from exc

    payload: dict[str, Any] = {
        "width": body.width,
        "height": body.height,
        "duration_sec": body.duration_sec,
        "steps": body.steps if body.steps is not None else recipe.steps,
        "remove_background": body.remove_background,
        "matting_model": body.matting_model,
    }
    if body.video_mode is not None:
        payload["mode"] = body.video_mode

    est = container.queue.estimate_submission(
        recipe=recipe,
        payload=payload,
        count=body.count,
    )
    summary = _build_estimate_summary(
        transition=est["transition"],
        load_s=float(est["estimated_load_seconds"]),
        wait_s=float(est["queue_wait_seconds"]),
        eta_s=float(est["eta_seconds"]),
        missing_gib=est["missing_weights_gib"],
    )
    return QueueEstimateResponse(**est, summary=summary)


@router.get(
    "/system/resources",
    operation_id="getServiceResources",
    response_model=ResourceSnapshot,
    summary="管理员按需采集整卡显存、系统可用内存和推理进程树 RSS",
    tags=["系统状态"],
)
def service_resources(
    container: ContainerDep, identity: ClientIdentityDep, response: Response
) -> ResourceSnapshot:
    if not identity.is_admin:
        raise HTTPException(403, "需要管理员密钥。")
    response.headers["Cache-Control"] = "no-store"
    gpu = None
    warnings = []
    if container.hardware.cuda_available:
        try:
            gpu = device_used_mib()
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            warnings.append(f"无法采集整卡显存 ({type(exc).__name__})")
    worker = psutil.Process()
    children = {}
    for child in worker.children(recursive=True):
        try:
            children[child.pid] = round(child.memory_info().rss / 2**20, 1)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            warnings.append(f"无法读取子进程 {child.pid} 的内存")
    return ResourceSnapshot(
        sampled_at=datetime.now(UTC),
        worker_pid=worker.pid,
        worker_rss_mib=round(worker.memory_info().rss / 2**20, 1),
        children_rss_mib=children,
        host_available_mib=int(psutil.virtual_memory().available // 2**20),
        device_used_mib=gpu,
        warnings=warnings,
    )


@router.get("/system/version", operation_id="getServiceVersion", response_model=Version)
def service_version(container: ContainerDep) -> Version:
    """监管进程在停止旧服务前复核真实队列状态。"""
    return Version(commit=_COMMIT, started_at=_STARTED, busy=container.queue.busy)


@router.post(
    "/system/tela/release",
    response_model=TelaReleaseResponse,
    operation_id="releaseTelaSession",
    summary="释放当前空闲驻留的 Tela 显存（默认热停泊到主机内存，支持 full 彻底释放）",
    tags=["系统状态"],
)
def release_tela_session(
    container: ContainerDep,
    identity: ClientIdentityDep,
    body: TelaReleaseRequest | None = None,
) -> TelaReleaseResponse:
    """mode=vram 时调用 tela_free_vram 归还显存并保留主机内存热停泊；mode=full 彻底退出子进程。"""
    require_admin_when_configured(container, identity)
    req_mode = body.mode if body is not None else "vram"
    with model_admission(container):
        if container.queue.tela_active:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                "Tela 任务正在生成或排队，请等待完成后再释放引擎。",
            )
        released, parked, unload_s = container.queue.release_idle_tela(mode=req_mode)
    if not released:
        msg = "当前无驻留的 Tela 引擎。"
    elif parked:
        msg = (
            f"已归还全部显存（耗时 {unload_s:.2f}s），"
            "权重热停泊在主机内存，下次同家族生成可秒级恢复。"
        )
    else:
        msg = f"已彻底释放 Tela 引擎与主机内存（耗时 {unload_s:.2f}s）。"
    return TelaReleaseResponse(
        released=released,
        parked=parked,
        mode="vram" if parked else "full",
        unload_s=unload_s,
        message=msg,
    )


@router.get(
    "/system/models",
    response_model=ModelResidencyResponse,
    operation_id="listModelResidency",
    summary="查看各模型在显存/内存(热停泊与 Page Cache)/硬盘中的分布、切换耗时与内存预载进度",
    tags=["系统状态"],
)
def list_model_residency(container: ContainerDep) -> ModelResidencyResponse:
    return container.queue.get_model_residency()


@router.post(
    "/system/models/{model_id}/prewarm",
    response_model=ModelResidencyResponse,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="prewarmModelToRam",
    summary="GPU 空闲时将指定模型预载并热停泊入主机内存池（完成后约 3.5～6s 秒切）",
    tags=["系统状态"],
)
def prewarm_model_to_ram(
    model_id: str,
    container: ContainerDep,
    mode: Annotated[
        Literal["auto", "warm_park"],
        Query(description="预载模式（仅支持空闲热停泊入池 warm_park，auto 与其等价）。"),
    ] = "warm_park",
) -> ModelResidencyResponse:
    try:
        return container.queue.start_manual_model_prewarm(model_id, mode=mode)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@router.post(
    "/system/models/{model_id}/evict",
    response_model=ModelResidencyResponse,
    operation_id="evictParkedModel",
    summary="手动释放热停泊池中指定模型的主机内存与 CUDA 上下文",
    tags=["系统状态"],
)
def evict_parked_model(
    model_id: str,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> ModelResidencyResponse:
    require_admin_when_configured(container, identity)
    try:
        return container.queue.evict_parked_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/system/models/prewarm/cancel",
    response_model=ModelResidencyResponse,
    operation_id="cancelModelPrewarm",
    summary="取消当前正在进行的后台模型权重内存预载",
    tags=["系统状态"],
)
def cancel_model_prewarm(container: ContainerDep) -> ModelResidencyResponse:
    return container.queue.cancel_model_prewarm()


@router.get(
    "/system/weights",
    response_model=TelaWeightsStatusResponse,
    operation_id="getTelaWeightsStatus",
    summary="查看各 Tela 权重包的本地缓存与预下载进度",
    tags=["系统状态"],
)
def get_tela_weights_status(container: ContainerDep) -> TelaWeightsStatusResponse:
    return TelaWeightsStatusResponse.model_validate(container.prefetcher.snapshot())


@router.post(
    "/system/weights/prefetch",
    response_model=TelaWeightsStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="prefetchTelaWeights",
    summary="后台预下载指定 Tela 权重包到本地缓存（不占用显存）",
    tags=["系统状态"],
)
def prefetch_tela_weights(
    body: TelaWeightPrefetchRequest,
    container: ContainerDep,
) -> TelaWeightsStatusResponse:
    try:
        snap = container.prefetcher.start(body.bundle_id)
    except KeyError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return TelaWeightsStatusResponse.model_validate(snap)


@router.get("/", include_in_schema=False)
def web_console() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")


@router.get(
    "/llms.txt",
    response_class=PlainTextResponse,
    operation_id="getLlmsTxt",
    summary="面向外部 AI Agent / LLM 的精简项目说明与 API 速查（Markdown）",
    tags=["系统状态"],
)
def get_llms_txt(request: Request, container: ContainerDep) -> PlainTextResponse:
    """返回符合 llms.txt 惯例的纯 Markdown 接入指南（含实时状态与 Dynamic Prompts 语法）。"""
    app_version = str(getattr(request.app, "version", APP_VERSION))
    hw = container.hardware
    summary = container.queue.get_queue_summary()
    resident = summary.resident_model
    if resident is not None:
        state_label = "热停泊(主机内存)" if summary.tela_parked else "显存驻留(零重载直出)"
        resident_line = f"{resident.detail_label} [{state_label}]"
    else:
        resident_line = "无（空闲，按首次请求自动装载）"

    template = LLMS_MD_PATH.read_text(encoding="utf-8")
    running_count = 1 if summary.running_feature is not None else 0
    content = (
        template.replace("__VERSION__", app_version)
        .replace("__ENGINE__", hw.effective_engine.value)
        .replace("__DEVICE__", hw.device_name)
        .replace("__RESIDENT_MODEL__", resident_line)
        .replace("__RUNNING__", str(running_count))
        .replace("__QUEUED__", str(summary.total_queued))
    )
    return PlainTextResponse(content=content, media_type="text/markdown; charset=utf-8")


@router.get(
    "/tips.md",
    response_class=PlainTextResponse,
    operation_id="getUsageTips",
    summary="获取 H3-Combo 实战使用技巧、实测耗时数据与底层原因指南（Markdown）",
    tags=["系统状态"],
)
def get_usage_tips() -> PlainTextResponse:
    """返回面向人类创作者与 AI Agent 的《使用技巧与底层原理指南》（被 /llms.txt 直接引用）。"""
    return PlainTextResponse(
        content=TIPS_MD_PATH.read_text(encoding="utf-8"),
        media_type="text/markdown; charset=utf-8",
    )


@router.get("/redoc", include_in_schema=False)
def redoc_v3_docs(request: Request) -> HTMLResponse:
    app = request.app
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{app.title} - ReDoc v3</title>
  <style>
    body {{
      margin: 0;
      padding: 0;
    }}
  </style>
</head>
<body>
  <redoc spec-url="{app.openapi_url}"></redoc>
  <script type="module" src="{REDOC_V3_JS_URL}"></script>
</body>
</html>
"""
    return HTMLResponse(content=html)


@router.get(
    "/system/status",
    response_model=SystemStatusResponse,
    operation_id="getSystemStatus",
    summary="获取系统硬件、队列汇总与实时活动状态",
    tags=["系统状态"],
)
def get_system_status(container: ContainerDep) -> SystemStatusResponse:
    return SystemStatusResponse(
        hardware=container.hardware,
        memory=sample_live_memory(container.hardware.cuda_available),
        queue=container.queue.get_queue_summary(),
        activity=container.activity.snapshot(),
    )


@router.get(
    "/system/activity",
    response_model=ServerActivitySnapshot,
    operation_id="getServerActivity",
    summary="查询服务器实时活动状态",
    tags=["系统状态"],
)
def get_server_activity(container: ContainerDep) -> ServerActivitySnapshot:
    return container.activity.snapshot()


@router.get(
    "/system/activity/events",
    operation_id="streamServerActivityEvents",
    summary="通过 SSE 实时订阅服务器全局活动流",
    tags=["系统状态"],
)
async def stream_server_activity_events(
    container: ContainerDep,
) -> EventSourceResponse:
    async def _event_gen() -> AsyncIterator[dict[str, str]]:
        async for snap in container.activity.subscribe():
            yield {
                "event": "activity",
                "data": snap.model_dump_json(),
            }

    return EventSourceResponse(_event_gen())


@router.get(
    "/system/logs",
    response_model=LogQueryResponse,
    operation_id="querySystemLogs",
    summary="按起始/结束行号或尾部增量查询全量内存运行日志",
    tags=["系统状态"],
)
def query_system_logs(
    container: ContainerDep,
    identity: ClientIdentityDep,
    start_line: Annotated[int | None, Query(ge=1)] = None,
    end_line: Annotated[int | None, Query(ge=1)] = None,
    after_line: Annotated[int | None, Query(ge=0)] = None,
    tail: Annotated[int, Query(ge=1, le=2000)] = 200,
    level: Annotated[str | None, Query()] = None,
    search: Annotated[str | None, Query(max_length=200)] = None,
) -> LogQueryResponse:
    require_admin_when_configured(container, identity)
    return container.log_store.query(
        start_line=start_line,
        end_line=end_line,
        after_line=after_line,
        tail=tail,
        level=level,
        search=search,
    )


@router.get(
    "/system/logs/download",
    operation_id="downloadSystemLogFile",
    summary="下载后端落盘的完整日志文件（h3_combo.log）",
    tags=["系统状态"],
)
def download_system_log_file(
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> FileResponse:
    require_admin_when_configured(container, identity)
    log_path = container.log_store.log_file
    if not log_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="日志文件尚未生成。",
        )
    return FileResponse(
        log_path,
        media_type="text/plain; charset=utf-8",
        filename=log_path.name,
    )
