"""批量产物打包下载（ZIP）与批量 ONNX CPU 透明抠图路由。"""

from __future__ import annotations

import asyncio
import os
import tempfile
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from h3_combo.scheduler import (
    ArtifactNotFoundError,
    JobNotFoundError,
    JobStatus,
)
from h3_combo.server.deps import ClientIdentityDep, ContainerDep
from h3_combo.server.state import AppContainer

router = APIRouter(tags=["产物获取"])

_ZIP_SPOOL_MAX_BYTES = 16 * 1024 * 1024
_ZIP_STREAM_CHUNK_BYTES = 64 * 1024
_TRANSPARENT_SUFFIXES = ("_transparent_ben2", "_transparent_birefnet", "_transparent")


class BatchZipRequest(BaseModel):
    """批量将多个已完成任务的产物打包为单个 ZIP 文件。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_ids: tuple[str, ...] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="待打包下载的任务 ID 列表（1～50 条）。",
    )
    include_transparent_only: bool = Field(
        default=False,
        description="为 true 时仅打包透明通道 PNG（*_transparent*.png），若某任务无透明图则跳过。",
    )


class BatchMattingRequest(BaseModel):
    """批量对多个已完成图片任务执行零 PyTorch ONNX CPU 透明通道抠图。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_ids: tuple[str, ...] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="待批量去背景的任务 ID 列表（1～20 条）。",
    )
    matting_model: Literal["ben2", "birefnet"] = Field(
        default="ben2",
        description="透明通道抠图引擎：ben2（极速 213MB）或 birefnet（发丝/半透明精细 897MB）。",
    )


class BatchMattingProcessedItem(BaseModel):
    """批量抠图中成功处理单条任务的结果。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str
    source_filename: str
    transparent_filename: str
    download_url: str
    elapsed_s: float


class BatchMattingSkippedItem(BaseModel):
    """批量抠图中被跳过的任务及原因。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str
    reason: str


class BatchMattingResponse(BaseModel):
    """批量 ONNX 透明通道抠图结果汇总。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    processed: list[BatchMattingProcessedItem]
    skipped: list[BatchMattingSkippedItem]
    processed_count: int
    message: str


def _dedupe_job_ids(job_ids: tuple[str, ...]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in job_ids:
        jid = raw.strip()
        if jid and jid not in seen:
            seen.add(jid)
            ordered.append(jid)
    return ordered


def _is_transparent_png(filename: str) -> bool:
    lower = filename.lower()
    return lower.endswith(".png") and "_transparent" in lower


def _resolve_double_matting_source(src_path: Path) -> tuple[Path, str]:
    """双抠防护：若输入本身为透明抠图产物且原图仍在同目录，回退到原始未抠图文件。"""
    base_stem = src_path.stem
    for suffix in _TRANSPARENT_SUFFIXES:
        if base_stem.endswith(suffix):
            base_stem = base_stem[: -len(suffix)] or "output"
            break
    input_path = src_path
    if base_stem != src_path.stem:
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            candidate = src_path.parent / f"{base_stem}{ext}"
            if candidate.is_file():
                input_path = candidate
                break
    return input_path, base_stem


def _build_zip_spooled(
    entries: list[tuple[Path, str]],
) -> tuple[tempfile.SpooledTemporaryFile[bytes], int]:
    """在内存/临时文件中以 ZIP_STORED 无压缩封装媒体文件（PNG/MP4 已压缩，零 CPU 浪费）。"""
    spool: tempfile.SpooledTemporaryFile[bytes] = tempfile.SpooledTemporaryFile(  # noqa: SIM115
        max_size=_ZIP_SPOOL_MAX_BYTES,
        mode="w+b",
    )
    try:
        with zipfile.ZipFile(
            spool,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as zf:
            for file_path, arcname in entries:
                zf.write(file_path, arcname=arcname, compress_type=zipfile.ZIP_STORED)
        spool.seek(0, os.SEEK_END)
        total_size = spool.tell()
        spool.seek(0)
    except Exception:
        spool.close()
        raise
    return spool, total_size


def _iter_spooled_file(spool: tempfile.SpooledTemporaryFile[bytes]) -> Iterator[bytes]:
    try:
        while True:
            chunk = spool.read(_ZIP_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            yield chunk
    finally:
        spool.close()


def _run_batch_matting_sync(
    container: AppContainer,
    *,
    job_ids: list[str],
    matting_model: Literal["ben2", "birefnet"],
    owner_id: str | None,
    is_admin: bool,
) -> BatchMattingResponse:
    processed: list[BatchMattingProcessedItem] = []
    skipped: list[BatchMattingSkippedItem] = []

    for jid in job_ids:
        try:
            container.queue.assert_job_access(
                jid,
                owner_id=owner_id,
                is_admin=is_admin,
            )
            snap = container.queue.get_job_snapshot(jid)
        except JobNotFoundError:
            skipped.append(BatchMattingSkippedItem(job_id=jid, reason="任务不存在"))
            continue
        except PermissionError:
            skipped.append(BatchMattingSkippedItem(job_id=jid, reason="无权操作其他用户的任务"))
            continue

        if snap.status != JobStatus.COMPLETED:
            skipped.append(
                BatchMattingSkippedItem(
                    job_id=jid,
                    reason=f"任务尚未完成（当前状态：{snap.status.value}）",
                )
            )
            continue

        non_thumb = [art for art in snap.artifacts if art.filename != "thumb.webp"]
        image_arts = [art for art in non_thumb if art.content_type.startswith("image/")]
        if not image_arts:
            has_video = any(art.content_type.startswith("video/") for art in non_thumb)
            reason = "视频任务不支持透明抠图" if has_video else "任务不包含可抠图的图片产物"
            skipped.append(BatchMattingSkippedItem(job_id=jid, reason=reason))
            continue

        primary = image_arts[0]
        try:
            src_path, _ = container.queue.resolve_artifact_path(jid, primary.filename)
        except (JobNotFoundError, ArtifactNotFoundError):
            skipped.append(BatchMattingSkippedItem(job_id=jid, reason="图片产物文件不存在"))
            continue

        input_path, base_stem = _resolve_double_matting_source(src_path)
        out_path = src_path.parent / f"{base_stem}_transparent_{matting_model}.png"

        try:
            result = container.matting.remove_background(
                input_path,
                out_path,
                model=matting_model,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            skipped.append(
                BatchMattingSkippedItem(
                    job_id=jid,
                    reason=f"ONNX 抠图失败：{exc}",
                )
            )
            continue

        updated = container.queue.register_derived_artifact(
            jid,
            result.output_path,
            prepend=True,
            matting_meta={
                "matting_model": result.model,
                "matting_s": result.elapsed_s,
                "matting_provider": result.provider,
            },
        )
        out_name = result.output_path.name
        download_url = next(
            (art.download_url for art in updated.artifacts if art.filename == out_name),
            f"/jobs/{jid}/artifacts/{out_name}",
        )
        processed.append(
            BatchMattingProcessedItem(
                job_id=jid,
                source_filename=input_path.name,
                transparent_filename=out_name,
                download_url=download_url,
                elapsed_s=result.elapsed_s,
            )
        )

    parts = [f"批量抠图完成：成功 {len(processed)} 张"]
    if skipped:
        parts.append(f"跳过 {len(skipped)} 条")
    message = "，".join(parts) + "。"
    return BatchMattingResponse(
        processed=processed,
        skipped=skipped,
        processed_count=len(processed),
        message=message,
    )


@router.post(
    "/jobs/batch-zip",
    operation_id="batchDownloadJobsZip",
    summary="将多个已完成任务的产物无压缩打包为单个 ZIP 文件流式下载",
)
async def batch_download_jobs_zip(
    body: BatchZipRequest,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> StreamingResponse:
    """按权限校验并筛选已完成任务产物（排除 thumb.webp），以 ZIP_STORED 快速打包返回。"""
    entries: list[tuple[Path, str]] = []
    used_arcnames: set[str] = set()

    for jid in _dedupe_job_ids(body.job_ids):
        try:
            container.queue.assert_job_access(
                jid,
                owner_id=identity.user_id,
                is_admin=identity.is_admin,
            )
            snap = container.queue.get_job_snapshot(jid)
        except (JobNotFoundError, PermissionError):
            continue

        if snap.status != JobStatus.COMPLETED:
            continue

        candidates = [art for art in snap.artifacts if art.filename != "thumb.webp"]
        if body.include_transparent_only:
            candidates = [art for art in candidates if _is_transparent_png(art.filename)]
        if not candidates:
            continue

        for art in candidates:
            try:
                file_path, _ = container.queue.resolve_artifact_path(jid, art.filename)
            except (JobNotFoundError, ArtifactNotFoundError):
                continue
            if not file_path.is_file():
                continue

            arcname = f"{jid[:8]}_{art.filename}"
            if arcname in used_arcnames:
                arcname = f"{jid}_{art.filename}"
            used_arcnames.add(arcname)
            entries.append((file_path, arcname))

    if not entries:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="未找到可打包下载的已完成产物（所选任务可能无权访问、尚未完成或不包含匹配文件）。",
        )

    spool, total_size = await asyncio.to_thread(_build_zip_spooled, entries)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    zip_filename = f"h3-combo-artifacts-{stamp}.zip"
    return StreamingResponse(
        _iter_spooled_file(spool),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{zip_filename}"',
            "Content-Length": str(total_size),
            "Cache-Control": "no-store",
        },
    )


@router.post(
    "/jobs/batch-remove-background",
    response_model=BatchMattingResponse,
    operation_id="batchRemoveBackground",
    summary="对多个已完成图片任务顺序执行零 PyTorch ONNX CPU 透明通道抠图",
)
async def batch_remove_background(
    body: BatchMattingRequest,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> BatchMattingResponse:
    """在工作线程中顺序执行 CPU ONNX 抠图（不阻塞事件循环），自动启用双抠防护与权限校验。"""
    unique_ids = _dedupe_job_ids(body.job_ids)
    return await asyncio.to_thread(
        _run_batch_matting_sync,
        container,
        job_ids=unique_ids,
        matting_model=body.matting_model,
        owner_id=identity.user_id,
        is_admin=identity.is_admin,
    )
