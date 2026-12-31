"""批量产物打包下载（ZIP）、批量 ONNX CPU 透明抠图与批量 FL2VA 图生视频路由。"""

from __future__ import annotations

import asyncio
import math
import os
import tempfile
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from h3_combo.benchmark_recipes import DEFAULT_TELA, SUPPORTED, VideoRecipe
from h3_combo.catalog import FeatureId, QualityPreset
from h3_combo.pipelines.dynamic_prompts import expand_dynamic_prompts, has_dynamic_syntax
from h3_combo.scheduler import (
    ArtifactNotFoundError,
    BenchmarkBusyError,
    JobNotFoundError,
    JobStatus,
)
from h3_combo.server.deps import ClientIdentityDep, ContainerDep, model_admission
from h3_combo.server.schemas import JobProgressSnapshot
from h3_combo.server.state import AppContainer

router = APIRouter(tags=["产物获取"])

_ZIP_SPOOL_MAX_BYTES = 16 * 1024 * 1024
_ZIP_STREAM_CHUNK_BYTES = 64 * 1024
_MAX_EXPANDED_PROMPT_CHARS = 4000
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


class BatchFl2vaRequest(BaseModel):
    """批量将多个已完成图片任务零上传提交为 FL2VA 首尾帧图生视频（支持无缝循环）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_ids: tuple[str, ...] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="待批量转视频的已完成图片任务 ID 列表（1～10 条）。",
    )
    prompt: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=16000),
        Field(
            description=(
                "统一动作与镜头描述，支持 Dynamic Prompts（{A|B|C}）；批内每张图独立展开。"
            ),
        ),
    ]
    dynamic_prompts: bool = Field(
        default=True,
        description="是否开启 Dynamic Prompts 动态提示词展开。",
    )
    dynamic_prompt_mode: Literal["random", "combinatorial"] = Field(
        default="random",
        description="动态提示词展开模式：random（批内去重随机）或 combinatorial（顺序笛卡尔）。",
    )
    loop_same_frame: bool = Field(
        default=True,
        description="为 true 时将同一张图片同时作为首帧与尾帧，生成无缝循环动效。",
    )
    resolution: Literal["480p", "720p"] = Field(
        default="480p",
        description="目标像素预算档位（480p ≈ 832×480；720p ≈ 1280×768），在未显式指定宽高时生效。",
    )
    match_image_aspect: bool = Field(
        default=True,
        description="为 true 且未指定 width/height 时，按每张原图纵横比自动对齐 32px 分辨率。",
    )
    width: int | None = Field(default=None, ge=256, le=1920, multiple_of=32, strict=True)
    height: int | None = Field(default=None, ge=256, le=1920, multiple_of=32, strict=True)
    duration_sec: float = Field(default=3.0, ge=3.0, le=15.0, description="视频时长（3～15 秒）。")
    generate_audio: bool = Field(default=False, description="是否生成 32kHz 立体声音轨。")
    audio_mode: Literal["auto", "generate", "forced", "none"] = Field(
        default="none",
        description="音轨策略：none（静音待机动画，默认）、generate 或 auto。",
    )
    seed: int = Field(default=42, ge=0, le=2**53 - 1, strict=True, description="起始随机种子。")
    recipe: VideoRecipe | None = Field(
        default=None,
        description="可选标准 FL2VA 配方（不可为 DWD）；默认使用 π-H3 1.5 4 步 + Video VAE。",
    )
    use_original_when_transparent: bool = Field(
        default=True,
        description="当主图为透明抠图 PNG 且同目录保留原图时，自动回退原图避免透明背景压黑。",
    )

    @property
    def resolved_recipe(self) -> VideoRecipe:
        return self.recipe if self.recipe is not None else DEFAULT_TELA

    @model_validator(mode="after")
    def validate_batch_fl2va(self) -> BatchFl2vaRequest:
        if (self.width is None) != (self.height is None):
            raise ValueError("width 与 height 必须同时指定或同时省略")
        if self.audio_mode == "forced":
            raise ValueError("首尾帧图生模式不支持保留原声（forced）")
        recipe = self.resolved_recipe
        if recipe not in SUPPORTED:
            raise ValueError("批量图生视频请使用标准 FL2VA 配方（π-H3 1.5 / AnyFlow 2.0）")
        if recipe.decoder == "dwd":
            raise ValueError("首尾帧图生模式不支持 DWD 免解码，请切换为 Video VAE（高质量档）")
        if (
            recipe.upscaler == "relayvsr-x2"
            and self.width is not None
            and self.height is not None
            and (
                self.width < 512
                or self.height < 512
                or self.width % 64 != 0
                or self.height % 64 != 0
            )
        ):
            raise ValueError("开启 RelayVSR ×2 时，宽高须为 64 的倍数且 ≥ 512 px")
        return self


class BatchFl2vaResponse(BaseModel):
    """批量 FL2VA 图生视频提交结果汇总。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    submitted: list[JobProgressSnapshot]
    skipped: list[BatchMattingSkippedItem]
    submitted_count: int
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


def _compute_aspect_aligned_size(
    image_path: Path,
    *,
    resolution: Literal["480p", "720p"],
    align: int = 32,
    min_dim: int = 256,
    max_dim: int = 1920,
) -> tuple[int, int]:
    """按原图纵横比与目标像素预算计算 align 像素对齐的 (width, height)。"""
    default_size = (1280, 768) if resolution == "720p" else (832, 480)
    try:
        with Image.open(image_path) as img:
            iw, ih = img.size
    except (OSError, UnidentifiedImageError):
        return default_size
    if iw <= 0 or ih <= 0:
        return default_size

    target_area = default_size[0] * default_size[1]
    aspect = iw / ih
    raw_w = math.sqrt(target_area * aspect)
    raw_h = math.sqrt(target_area / aspect)

    def _snap(val: float) -> int:
        snapped = round(val / align) * align
        return max(min_dim, min(max_dim, snapped))

    return _snap(raw_w), _snap(raw_h)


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
    eligible: list[tuple[str, Path, Path]] = []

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
        eligible.append((jid, input_path, out_path))

    # 当 GPU 队列空闲且环境支持 ONNX CUDA 时：
    # 若批量 >= 2 张或使用重型 BiRefNet，且 Tela 当前占满显存，先自动热停泊 Tela（~3-5s），
    # 再全批走 ONNX GPU（10 张 BiRefNet 从 ~210s 压至 ~6s），批末立刻归还显存供 Tela 热恢复。
    want_gpu = False
    if eligible and not container.queue.busy and container.matting.cuda_available():
        want_gpu = True
        summary = container.queue.get_queue_summary()
        if (
            summary.tela_resident
            and not summary.tela_parked
            and (len(eligible) >= 2 or matting_model == "birefnet")
        ):
            container.queue.release_idle_tela(mode="vram")

    try:
        for jid, input_path, out_path in eligible:
            try:
                result = container.matting.remove_background(
                    input_path,
                    out_path,
                    model=matting_model,
                    prefer_gpu=want_gpu and not container.queue.busy,
                    release_gpu_after=False,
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
    finally:
        if want_gpu:
            container.matting.release_gpu()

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


@router.post(
    "/jobs/batch-fl2va",
    response_model=BatchFl2vaResponse,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="batchSubmitFl2va",
    summary="批量将多张已完成图片零上传提交为 FL2VA 图生视频（默认首尾同图无缝循环）",
    tags=["任务提交"],
)
def batch_submit_fl2va(
    body: BatchFl2vaRequest,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> BatchFl2vaResponse:
    """按所选已完成图片任务直接从磁盘零上传入队 FL2VA 视频任务，依托同主干亲和队列连续生成。"""
    recipe = body.resolved_recipe
    align = 64 if recipe.upscaler == "relayvsr-x2" else 32
    min_dim = 512 if recipe.upscaler == "relayvsr-x2" else 256
    fixed_size: tuple[int, int] | None = (
        (body.width, body.height)
        if body.width is not None and body.height is not None
        else (
            None
            if body.match_image_aspect
            else ((1280, 768) if body.resolution == "720p" else (832, 480))
        )
    )

    eligible: list[tuple[str, Path, int, int]] = []
    skipped: list[BatchMattingSkippedItem] = []

    for jid in _dedupe_job_ids(body.job_ids):
        try:
            container.queue.assert_job_access(
                jid,
                owner_id=identity.user_id,
                is_admin=identity.is_admin,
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
            reason = "视频任务不能作为图生视频输入" if has_video else "任务不包含可用图片产物"
            skipped.append(BatchMattingSkippedItem(job_id=jid, reason=reason))
            continue

        primary = image_arts[0]
        try:
            src_path, _ = container.queue.resolve_artifact_path(jid, primary.filename)
        except (JobNotFoundError, ArtifactNotFoundError):
            skipped.append(BatchMattingSkippedItem(job_id=jid, reason="图片产物文件不存在"))
            continue

        input_path = (
            _resolve_double_matting_source(src_path)[0]
            if body.use_original_when_transparent
            else src_path
        )
        if not input_path.is_file():
            skipped.append(BatchMattingSkippedItem(job_id=jid, reason="图片产物文件不存在"))
            continue

        if fixed_size is not None:
            w, h = fixed_size
        else:
            w, h = _compute_aspect_aligned_size(
                input_path,
                resolution=body.resolution,
                align=align,
                min_dim=min_dim,
            )
        eligible.append((jid, input_path, w, h))

    if not eligible:
        return BatchFl2vaResponse(
            submitted=[],
            skipped=skipped,
            submitted_count=0,
            message=f"未提交任何视频任务（跳过 {len(skipped)} 条）。",
        )

    use_dynamic = body.dynamic_prompts and has_dynamic_syntax(body.prompt)
    dynamic_meta: dict[str, str] = {}
    if not use_dynamic:
        if len(body.prompt) > _MAX_EXPANDED_PROMPT_CHARS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="提示词长度不能超过 4000 字符（超过 4000 字符仅支持动态提示词模板）。",
            )
        expanded_prompts = [body.prompt] * len(eligible)
    else:
        per_item_seeds = [
            ((body.seed + idx) ^ (idx * 2654435761)) & 0xFFFFFFFF for idx in range(len(eligible))
        ]
        raw_expanded = expand_dynamic_prompts(
            body.prompt,
            len(eligible),
            seeds=per_item_seeds,
            mode=body.dynamic_prompt_mode,
        )
        expanded_prompts = []
        for item in raw_expanded:
            cleaned = item.strip()
            if not cleaned:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="动态提示词展开结果为空，请检查模板中的空分支。",
                )
            if len(cleaned) > _MAX_EXPANDED_PROMPT_CHARS:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="动态提示词展开后的单条提示词超过 4000 字符上限，请精简选项长度。",
                )
            expanded_prompts.append(cleaned)
        dynamic_meta = {
            "dynamic_prompt_template": body.prompt,
            "dynamic_prompt_mode": body.dynamic_prompt_mode,
        }

    effective_generate_audio = body.audio_mode != "none" and (
        body.audio_mode == "generate" or body.generate_audio
    )
    effective_audio_mode: Literal["auto", "generate", "forced", "none"] = (
        body.audio_mode if effective_generate_audio else "none"
    )

    submitted: list[JobProgressSnapshot] = []
    with model_admission(container, tela=True):
        try:
            for idx, (src_jid, input_path, w, h) in enumerate(eligible):
                longest = max(w, h)
                if longest >= 1600:
                    preset = QualityPreset.P1080
                elif longest >= 1024:
                    preset = QualityPreset.P720
                else:
                    preset = QualityPreset.P480

                item_seed = (body.seed + idx) % (2**53)
                first_path = str(input_path)
                last_path = first_path if body.loop_same_frame else None
                snap = container.queue.submit_job(
                    feature_id=FeatureId.VIDEO_TELA,
                    owner_id=identity.user_id,
                    quality_preset=preset,
                    tela_recipe=recipe,
                    payload={
                        "prompt": expanded_prompts[idx],
                        **dynamic_meta,
                        "mode": "fl2va",
                        "seed": item_seed,
                        "variation_strength": 0,
                        "variation_seed": None,
                        "width": w,
                        "height": h,
                        "duration_sec": body.duration_sec,
                        "steps": recipe.steps,
                        "generate_audio": effective_generate_audio,
                        "audio_mode": effective_audio_mode,
                        "first_frame_path": first_path,
                        "last_frame_path": last_path,
                        "has_first_frame": True,
                        "has_last_frame": last_path is not None,
                        "reference_image_paths": [],
                        "reference_video_paths": [],
                        "reference_audio_paths": [],
                        "ref_count": 0,
                        "ref_video_count": 0,
                        "ref_audio_count": 0,
                        "source_image_job_id": src_jid,
                    },
                )
                submitted.append(snap)
        except BenchmarkBusyError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    parts = [f"批量 FL2VA 已入队 {len(submitted)} 条视频任务"]
    if skipped:
        parts.append(f"跳过 {len(skipped)} 条")
    message = "，".join(parts) + "。"
    return BatchFl2vaResponse(
        submitted=submitted,
        skipped=skipped,
        submitted_count=len(submitted),
        message=message,
    )
