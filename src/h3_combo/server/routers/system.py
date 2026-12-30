from __future__ import annotations

import os
import subprocess
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import psutil
from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from h3_combo.catalog import FeatureId, StorageTier
from h3_combo.config import device_used_mib, sample_live_memory
from h3_combo.deployment import current_commit
from h3_combo.server.deps import ClientIdentityDep, ContainerDep
from h3_combo.server.log_store import LogQueryResponse
from h3_combo.server.schemas import (
    AccelerationConfig,
    AccelerationStatusResponse,
    ServerActivitySnapshot,
    SystemStatusResponse,
)

WEB_DIR = Path(__file__).resolve().parent.parent.parent / "web"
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
    """整卡计入其他程序和驱动。RSS 可能重复计算共享页。显存不可测时返回 null。"""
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
    """监管进程在停止旧服务前复核真实队列、装载和预取状态。"""
    busy = container.queue.busy or container.loader.busy or container.prefetcher.busy
    return Version(commit=_COMMIT, started_at=_STARTED, busy=busy)


@router.get("/", include_in_schema=False)
def web_console() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")


@router.get("/redoc", include_in_schema=False)
def redoc_v3_docs(request: Request) -> HTMLResponse:
    """提供 ReDoc v3（ES Module）交互式 OpenAPI 文档页面。"""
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
    """返回 CUDA 硬件档位、实时显存/内存占用、队列深度以及服务器当前实时活动状态。"""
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
    summary="查询服务器实时活动状态（下载/载入/推理步数与时间线）",
    tags=["系统状态"],
)
def get_server_activity(container: ContainerDep) -> ServerActivitySnapshot:
    """类 WanGP 顶栏的实时播报接口：展示下载分片/网速、权重载入、推理步数与活动日志。"""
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
    """建立 SSE 长连接，实时推送下载进度、权重载入、显存迁移与推理步数更新。"""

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
    start_line: Annotated[
        int | None,
        Query(ge=1, description="起始行号（1-indexed，包含）。"),
    ] = None,
    end_line: Annotated[
        int | None,
        Query(ge=1, description="结束行号（1-indexed，包含）。"),
    ] = None,
    after_line: Annotated[
        int | None,
        Query(ge=0, description="增量拉取游标：仅返回大于该行号的新增日志。"),
    ] = None,
    tail: Annotated[
        int,
        Query(ge=1, le=2000, description="未指定起止行时默认返回的最新行数。"),
    ] = 200,
    level: Annotated[
        str | None,
        Query(description="可选日志级别筛选（ALL/DEBUG/INFO/WARNING/ERROR）。"),
    ] = None,
    search: Annotated[
        str | None,
        Query(max_length=200, description="可选关键词过滤（不区分大小写）。"),
    ] = None,
) -> LogQueryResponse:
    """查询全量内存日志（同步落盘到文件），支持起止行区间查看与向上滚动翻页。"""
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
def download_system_log_file(container: ContainerDep) -> FileResponse:
    """直接下载当前服务落盘的原始日志文件。"""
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


@router.get(
    "/acceleration",
    response_model=AccelerationStatusResponse,
    operation_id="getAccelerationConfig",
    summary="查询当前 CUDA 加速配置与硬件预估方案",
    tags=["CUDA 加速配置"],
)
def get_acceleration_config(container: ContainerDep) -> AccelerationStatusResponse:
    """查看当前加速开关及经硬件探测与安全护栏处理后的预估方案。"""
    svc = container.pipeline_service
    return AccelerationStatusResponse(
        config=svc.get_acceleration_config(),
        resolved_flash_vram=svc.resolve_plan_for_feature(
            FeatureId.VIDEO_FLASH_FL2VA, StorageTier.VRAM
        ),
        resolved_pro_vram=svc.resolve_plan_for_feature(FeatureId.VIDEO_PRO_FL2VA, StorageTier.VRAM),
        resolved_pro_offload=svc.resolve_plan_for_feature(
            FeatureId.VIDEO_PRO_FL2VA, StorageTier.OFFLOAD_STREAM
        ),
    )


@router.put(
    "/acceleration",
    response_model=AccelerationStatusResponse,
    operation_id="updateAccelerationConfig",
    summary="热更新 CUDA 加速配置",
    tags=["CUDA 加速配置"],
)
def update_acceleration_config(
    body: AccelerationConfig,
    container: ContainerDep,
) -> AccelerationStatusResponse:
    """热切换 Attention 内核、量化精度、换页引擎、跳步缓存与 torch.compile 开关。"""
    svc = container.pipeline_service
    svc.set_acceleration_config(body)
    return AccelerationStatusResponse(
        config=svc.get_acceleration_config(),
        resolved_flash_vram=svc.resolve_plan_for_feature(
            FeatureId.VIDEO_FLASH_FL2VA, StorageTier.VRAM
        ),
        resolved_pro_vram=svc.resolve_plan_for_feature(FeatureId.VIDEO_PRO_FL2VA, StorageTier.VRAM),
        resolved_pro_offload=svc.resolve_plan_for_feature(
            FeatureId.VIDEO_PRO_FL2VA, StorageTier.OFFLOAD_STREAM
        ),
    )
