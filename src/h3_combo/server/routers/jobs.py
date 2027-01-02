from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Response, status
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse

from h3_combo.benchmark_recipes import (
    RecipeCatalog,
    is_diffusers_image_model,
    is_diffusers_video_model,
)
from h3_combo.catalog import FeatureId, QualityPreset
from h3_combo.config import EngineMode
from h3_combo.pipelines.dynamic_prompts import expand_dynamic_prompts, has_dynamic_syntax
from h3_combo.pipelines.onnx_matting import probe_free_vram_gb
from h3_combo.pipelines.tela_upscaler import resolve_upscale_paths
from h3_combo.scheduler import (
    ArtifactNotFoundError,
    BenchmarkBusyError,
    JobNotFoundError,
    JobStatus,
)
from h3_combo.server.deps import (
    ClientIdentityDep,
    ContainerDep,
    model_admission,
    resolve_assets_or_404,
)
from h3_combo.server.schemas import (
    ArtifactSearchItem,
    ArtifactSearchResponse,
    BatchDeleteJobsRequest,
    BatchDeleteJobsResponse,
    InterpolateVideoRequest,
    JobArtifactsResponse,
    JobListResponse,
    JobOwnerSummary,
    JobProgressSnapshot,
    RemoveBackgroundRequest,
    TelaImageRequest,
    TelaVideoRequest,
    UpscaleArtifactRequest,
)

router = APIRouter()


@router.get("/benchmarks/options", operation_id="listBenchmarkOptions", tags=["任务提交"])
def list_benchmark_options() -> RecipeCatalog:
    """返回纯 Tela 配方目录、推荐档位、显示标签及资料链接。"""
    return RecipeCatalog()


def _check_tela_variation(
    container: ContainerDep, strength: int, *, is_ideogram: bool = False
) -> None:
    if is_ideogram and 0 < strength < 100:
        raise HTTPException(
            409, "当前模型暂不支持中间 SLERP 随机度，请选择 0%（固定种子）或 100%（自由创意）"
        )
    if (
        container.hardware.effective_engine == EngineMode.CUDA
        and 0 < strength < 100
        and (container.hardware.sm_major, container.hardware.sm_minor) != (8, 9)
    ):
        raise HTTPException(409, "中间随机程度需要 SM 8.9 显卡（如 L4），当前支持 0% 或 100%")


_MAX_EXPANDED_PROMPT_CHARS = 4000


def _resolve_batch_prompts(
    body: TelaImageRequest | TelaVideoRequest,
    noise_list: list[dict[str, int]],
) -> tuple[list[str], dict[str, str]]:
    """展开或校验批次提示词，返回每条任务的最终提示词与动态模板元信息。"""
    use_dynamic = body.dynamic_prompts and has_dynamic_syntax(body.prompt)
    if not use_dynamic:
        if len(body.prompt) > _MAX_EXPANDED_PROMPT_CHARS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="提示词长度不能超过 4000 字符（超过 4000 字符仅支持动态提示词模板）。",
            )
        return [body.prompt] * len(noise_list), {}

    per_item_seeds = [
        (
            int(n["variation_seed"] if n.get("variation_seed") is not None else n["seed"])
            ^ (idx * 2654435761)
        )
        & 0xFFFFFFFF
        for idx, n in enumerate(noise_list)
    ]
    raw_expanded = expand_dynamic_prompts(
        body.prompt,
        len(noise_list),
        seeds=per_item_seeds,
        mode=body.dynamic_prompt_mode,
    )
    expanded: list[str] = []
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
        expanded.append(cleaned)
    return expanded, {
        "dynamic_prompt_template": body.prompt,
        "dynamic_prompt_mode": body.dynamic_prompt_mode,
    }


@router.post(
    "/jobs/image/tela",
    response_model=list[JobProgressSnapshot],
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitTelaImages",
    summary="提交 Tela 图片生成 / Ideogram 4.6 多图编辑任务（支持 1～10 张批量）",
    tags=["任务提交"],
)
def submit_tela_images(
    body: TelaImageRequest, container: ContainerDep, identity: ClientIdentityDep
) -> list[JobProgressSnapshot]:
    """按同一配方提交 1～10 张独立 PNG（支持 MiniMax H3-Image 与 Ideogram 4.6 dev）。

    - 支持 Dynamic Prompts（默认开启）：批内每张图独立展开不同组合，`prompt_preview` 显示展开文本，
      `params_summary.dynamic_prompt_template` 保留原模板。
    - 可开启 `remove_background=true` 在出图后由 ONNX CPU 抠出透明 PNG（保留原图）。
    - 不传 `X-H3-Owner-Id` 时创建的任务为公开产物，所有人可见。
    """
    recipe = body.resolved_recipe
    is_ideogram = recipe.model == "ideogram-4.6"
    is_diffusers = is_diffusers_image_model(recipe.model)
    _check_tela_variation(
        container, body.variation_strength, is_ideogram=is_ideogram or is_diffusers
    )

    ref_paths = (
        resolve_assets_or_404(container, body.reference_asset_ids)
        if body.reference_asset_ids
        else []
    )
    canvas_path = (
        resolve_assets_or_404(container, (body.canvas_asset_id,))[0]
        if body.canvas_asset_id
        else None
    )
    mask_path = (
        resolve_assets_or_404(container, (body.mask_asset_id,))[0] if body.mask_asset_id else None
    )
    eff_width = 0 if (body.match_ref_size or canvas_path) else body.width
    eff_height = 0 if (body.match_ref_size or canvas_path) else body.height

    pixels, longest = body.width * body.height, max(body.width, body.height)
    preset = QualityPreset.IMG_1K
    if pixels >= 9_000_000 or longest >= 3072:
        preset = QualityPreset.IMG_4K
    elif pixels >= 2_500_000 or longest >= 1600:
        preset = QualityPreset.IMG_2K

    noise_list = body.noise_batch(body.count)
    expanded_prompts, dynamic_meta = _resolve_batch_prompts(body, noise_list)

    if is_diffusers:
        feature_id = FeatureId.IMAGE_DIFFUSERS
    elif is_ideogram:
        feature_id = FeatureId.IMAGE_IDEOGRAM
    else:
        feature_id = FeatureId.IMAGE_T2I
    with model_admission(container):
        try:
            return [
                container.queue.submit_job(
                    feature_id=feature_id,
                    owner_id=identity.user_id,
                    quality_preset=preset,
                    tela_recipe=recipe,
                    payload={
                        "prompt": expanded_prompts[idx],
                        **dynamic_meta,
                        **noise,
                        "width": eff_width,
                        "height": eff_height,
                        "steps": body.resolved_steps,
                        "match_ref_size": body.match_ref_size,
                        "ref_count": len(ref_paths),
                        "reference_image_paths": ref_paths,
                        "canvas_path": canvas_path,
                        "mask_path": mask_path,
                        "has_canvas": canvas_path is not None,
                        "has_mask": mask_path is not None,
                        "denoise": body.denoise,
                        "mask_feather": body.mask_feather,
                        "mask_invert": body.mask_invert,
                        "facefix": body.facefix,
                        "remove_background": body.remove_background,
                        "native_rgba": bool(
                            body.native_rgba and recipe.model == "qwen-image-2.1-turbo"
                        ),
                        "matting_model": body.matting_model,
                    },
                )
                for idx, noise in enumerate(noise_list)
            ]
        except BenchmarkBusyError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@router.post(
    "/jobs/video/tela",
    response_model=list[JobProgressSnapshot],
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitTelaVideo",
    summary="提交 Tela 视频任务（支持文生视频、首尾帧图生 FL2VA 与多图/视频参考 Ref2VA）",
    tags=["任务提交"],
)
def submit_tela_video(
    body: TelaVideoRequest, container: ContainerDep, identity: ClientIdentityDep
) -> list[JobProgressSnapshot]:
    """提交 1～4 条纯 Tela 视频任务，覆盖 `t2v`、`fl2va` 与 `ref2va` 多图/视频/音频参考。

    - 支持 Dynamic Prompts（默认开启）：批内逐条独立展开，并在 `params_summary` 保留原模板。
    - `ref2va` 支持 8 张参考图（`<Picture 1..8>`）、4 段参考视频（`<Video 1..4>`）与 4 段音频
      （`<Audio 1..4>`），所有参考素材自动归档至 `GET /jobs/{job_id}/references/{filename}`。
    """
    recipe = body.resolved_recipe
    is_diffusers_video = is_diffusers_video_model(recipe.model)
    _check_tela_variation(container, body.variation_strength, is_ideogram=is_diffusers_video)
    width, height = body.resolved_size
    longest = max(width, height)
    if longest >= 1600:
        preset = QualityPreset.P1080
    elif longest >= 1024:
        preset = QualityPreset.P720
    else:
        preset = QualityPreset.P480

    first_frame_path: str | None = None
    last_frame_path: str | None = None
    if body.first_frame_asset_id:
        first_frame_path = resolve_assets_or_404(container, (body.first_frame_asset_id,))[0]
    if body.last_frame_asset_id:
        last_frame_path = resolve_assets_or_404(container, (body.last_frame_asset_id,))[0]

    extend_video_path: str | None = None
    if body.extend_video_asset_id:
        extend_video_path = resolve_assets_or_404(container, (body.extend_video_asset_id,))[0]
    dub_video_path: str | None = None
    if body.dub_video_asset_id:
        dub_video_path = resolve_assets_or_404(container, (body.dub_video_asset_id,))[0]
    canvas_path: str | None = None
    if body.canvas_video_asset_id:
        canvas_path = resolve_assets_or_404(container, (body.canvas_video_asset_id,))[0]
    mask_path: str | None = None
    if body.mask_asset_id:
        mask_path = resolve_assets_or_404(container, (body.mask_asset_id,))[0]

    ref_image_paths = (
        resolve_assets_or_404(container, body.reference_image_asset_ids)
        if body.reference_image_asset_ids
        else []
    )
    ref_video_paths = (
        resolve_assets_or_404(container, body.reference_video_asset_ids)
        if body.reference_video_asset_ids
        else []
    )
    ref_audio_paths = (
        resolve_assets_or_404(container, body.reference_audio_asset_ids)
        if body.reference_audio_asset_ids
        else []
    )

    noise_list = body.noise_batch(body.count)
    expanded_prompts, dynamic_meta = _resolve_batch_prompts(body, noise_list)

    video_feature_id = FeatureId.VIDEO_DIFFUSERS if is_diffusers_video else FeatureId.VIDEO_TELA
    eff_generate_audio = (
        False if is_diffusers_video else (True if body.mode == "dub" else body.generate_audio)
    )
    eff_audio_mode = (
        "none" if is_diffusers_video else ("generate" if body.mode == "dub" else body.audio_mode)
    )
    with model_admission(container):
        try:
            return [
                container.queue.submit_job(
                    feature_id=video_feature_id,
                    owner_id=identity.user_id,
                    quality_preset=preset,
                    tela_recipe=recipe,
                    payload={
                        "prompt": expanded_prompts[idx],
                        **dynamic_meta,
                        "mode": body.mode,
                        **noise,
                        "width": width,
                        "height": height,
                        "duration_sec": body.duration_sec,
                        "steps": body.resolved_steps,
                        "generate_audio": eff_generate_audio,
                        "audio_mode": eff_audio_mode,
                        "negative_prompt": body.negative_prompt.strip()
                        if body.negative_prompt and body.negative_prompt.strip()
                        else None,
                        "guidance_scale": body.guidance_scale,
                        "guidance_scale_2": body.guidance_scale_2,
                        "first_frame_path": first_frame_path,
                        "last_frame_path": last_frame_path,
                        "has_first_frame": first_frame_path is not None,
                        "has_last_frame": last_frame_path is not None,
                        "reference_image_paths": ref_image_paths,
                        "reference_video_paths": ref_video_paths,
                        "reference_audio_paths": ref_audio_paths,
                        "ref_count": len(ref_image_paths),
                        "ref_video_count": len(ref_video_paths),
                        "ref_audio_count": len(ref_audio_paths),
                        "remake_pins": body.remake_pins.strip()
                        if body.remake_pins and body.remake_pins.strip()
                        else None,
                        "extend_video_path": extend_video_path,
                        "extend_anchor": body.extend_anchor,
                        "extend_soft": body.extend_soft,
                        "dub_video_path": dub_video_path,
                        "canvas_path": canvas_path,
                        "mask_path": mask_path,
                        "has_canvas": canvas_path is not None,
                        "has_mask": mask_path is not None,
                        "denoise": body.denoise,
                        "mask_feather": body.mask_feather,
                        "mask_invert": body.mask_invert,
                        "facefix": body.facefix,
                    },
                )
                for idx, noise in enumerate(noise_list)
            ]
        except BenchmarkBusyError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


def _parse_time_bound(raw: str | None, *, end_of_day: bool = False) -> float | None:
    """解析时间筛选边界：支持 Unix 秒/毫秒时间戳、ISO-8601 与 YYYY-MM-DD。"""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except ValueError:
        pass
    else:
        if numeric >= 1e11:
            numeric /= 1000.0
        if numeric < 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"时间参数无效：{raw}",
            )
        return numeric

    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            dt = datetime.fromisoformat(text).replace(tzinfo=UTC)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"日期格式无效（期望 Unix 时间戳或 ISO-8601）：{raw}",
            ) from exc
        if end_of_day:
            dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        return dt.timestamp()

    iso_text = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(iso_text)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"时间格式无效（期望 Unix 时间戳或 ISO-8601）：{raw}",
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


@router.get(
    "/jobs",
    response_model=JobListResponse,
    operation_id="listJobs",
    summary="按用户身份与 ID / 时间 / 媒体类型筛选任务与产物",
    tags=["进度监控"],
)
def list_jobs(
    container: ContainerDep,
    identity: ClientIdentityDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    owner_id: Annotated[str | None, Query()] = None,
    job_id: Annotated[str | None, Query(description="按任务 ID 精确或前缀模糊筛选。")] = None,
    modality: Annotated[Literal["all", "image", "video"], Query()] = "all",
    media_type: Annotated[
        Literal["all", "image", "video"] | None,
        Query(description="媒体类型筛选（image / video，与 modality 等价）。"),
    ] = None,
    started_after: Annotated[
        str | None,
        Query(description="起始生成时间下界（Unix 秒/毫秒时间戳或 ISO-8601）。"),
    ] = None,
    started_before: Annotated[
        str | None,
        Query(description="起始生成时间上界（Unix 秒/毫秒时间戳或 ISO-8601）。"),
    ] = None,
    q: Annotated[str | None, Query(description="按 ID / 提示词 / 文件名关键词搜索。")] = None,
    job_status: Annotated[JobStatus | None, Query(alias="status")] = None,
) -> JobListResponse:
    eff_modality = media_type if media_type is not None else modality
    after_ts = _parse_time_bound(started_after, end_of_day=False)
    before_ts = _parse_time_bound(started_before, end_of_day=True)

    if identity.is_admin:
        snapshots, total, owner_stats = container.queue.list_jobs(
            owner_id=owner_id,
            include_all=True,
            job_id=job_id,
            modality=eff_modality,
            status_filter=job_status,
            started_after_ts=after_ts,
            started_before_ts=before_ts,
            query=q,
            limit=limit,
            offset=offset,
        )
        owners = tuple(
            JobOwnerSummary(
                owner_id=oid if oid is not None else "__legacy__",
                label=(
                    "公开（未标记）"
                    if oid is None
                    else ("本人 (" + oid + ")" if oid == identity.user_id else oid)
                ),
                job_count=cnt,
                latest_at=latest_at,
            )
            for oid, cnt, latest_at in owner_stats
        )
        return JobListResponse(
            viewer_role="admin",
            viewer_user_id=identity.user_id,
            admin_secret_invalid=False,
            total=total,
            jobs=tuple(snapshots),
            owners=owners,
        )

    snapshots, total, _ = container.queue.list_jobs(
        owner_id=identity.user_id,
        include_all=False,
        job_id=job_id,
        modality=eff_modality,
        status_filter=job_status,
        started_after_ts=after_ts,
        started_before_ts=before_ts,
        query=q,
        limit=limit,
        offset=offset,
    )
    return JobListResponse(
        viewer_role="user",
        viewer_user_id=identity.user_id,
        admin_secret_invalid=identity.admin_secret_invalid,
        total=total,
        jobs=tuple(snapshots),
        owners=(),
    )


@router.get(
    "/artifacts",
    response_model=ArtifactSearchResponse,
    operation_id="searchArtifacts",
    summary="按任务 ID、生成开始时间戳与媒体类型（图片/视频）筛选产物列表",
    tags=["产物获取"],
)
def search_artifacts(
    container: ContainerDep,
    identity: ClientIdentityDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    job_id: Annotated[str | None, Query(description="按任务 ID 精确或前缀筛选。")] = None,
    media_type: Annotated[
        Literal["all", "image", "video"],
        Query(description="媒体类型：all / image / video。"),
    ] = "all",
    started_after: Annotated[
        str | None,
        Query(description="生成开始时间下界（Unix 秒/毫秒时间戳或 ISO-8601）。"),
    ] = None,
    started_before: Annotated[
        str | None,
        Query(description="生成开始时间上界（Unix 秒/毫秒时间戳或 ISO-8601）。"),
    ] = None,
    owner_id: Annotated[str | None, Query(description="仅管理员生效：按归属用户筛选。")] = None,
    q: Annotated[str | None, Query(description="按 ID / 提示词 / 文件名关键词搜索。")] = None,
) -> ArtifactSearchResponse:
    after_ts = _parse_time_bound(started_after, end_of_day=False)
    before_ts = _parse_time_bound(started_before, end_of_day=True)
    rows, total = container.queue.list_artifacts(
        owner_id=owner_id if identity.is_admin else identity.user_id,
        include_all=identity.is_admin,
        job_id=job_id,
        media_type=media_type,
        started_after_ts=after_ts,
        started_before_ts=before_ts,
        query=q,
        limit=limit,
        offset=offset,
    )
    return ArtifactSearchResponse(
        viewer_role="admin" if identity.is_admin else "user",
        viewer_user_id=identity.user_id,
        total=total,
        items=tuple(ArtifactSearchItem.model_validate(row) for row in rows),
    )


@router.get(
    "/jobs/{job_id}",
    response_model=JobProgressSnapshot,
    operation_id="getJobProgress",
    summary="轮询指定任务的实时进度与状态",
    tags=["进度监控"],
)
def get_job_progress(job_id: str, container: ContainerDep) -> JobProgressSnapshot:
    try:
        return container.queue.get_job_snapshot(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/jobs/{job_id}/events",
    operation_id="streamJobProgressEvents",
    summary="通过 SSE 实时订阅任务进度流",
    tags=["进度监控"],
)
async def stream_job_progress_events(
    job_id: str,
    container: ContainerDep,
) -> EventSourceResponse:
    try:
        container.queue.get_job_snapshot(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    async def _event_gen() -> AsyncIterator[dict[str, str]]:
        async for snap in container.queue.subscribe(job_id):
            yield {
                "event": "progress",
                "data": snap.model_dump_json(),
            }

    return EventSourceResponse(_event_gen())


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=JobProgressSnapshot,
    operation_id="cancelJob",
    summary="取消排队中或运行中的任务",
    tags=["进度监控"],
)
def cancel_job(
    job_id: str,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> JobProgressSnapshot:
    try:
        return container.queue.cancel_job(
            job_id,
            owner_id=identity.user_id,
            is_admin=identity.is_admin,
        )
    except JobNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc


@router.delete(
    "/jobs/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteJob",
    summary="永久删除已结束的历史任务及其磁盘产物",
    tags=["进度监控"],
)
def delete_job(job_id: str, container: ContainerDep, identity: ClientIdentityDep) -> Response:
    try:
        container.queue.delete_job(
            job_id,
            owner_id=identity.user_id,
            is_admin=identity.is_admin,
        )
    except JobNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except BenchmarkBusyError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/jobs/batch-delete",
    response_model=BatchDeleteJobsResponse,
    operation_id="batchDeleteJobs",
    summary="批量永久删除已结束的历史任务及其磁盘产物（自动跳过运行/排队任务）",
    tags=["进度监控"],
)
def batch_delete_jobs(
    body: BatchDeleteJobsRequest,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> BatchDeleteJobsResponse:
    deleted, skipped_running, denied_or_missing = container.queue.batch_delete_jobs(
        job_ids=body.job_ids,
        owner_id=identity.user_id,
        is_admin=identity.is_admin,
        target_owner_id=body.owner_id if identity.is_admin else None,
    )
    parts = [f"已永久删除 {len(deleted)} 条任务产物"]
    if skipped_running:
        parts.append(f"跳过 {len(skipped_running)} 条进行中任务")
    if denied_or_missing:
        parts.append(f"忽略 {len(denied_or_missing)} 条无权或不存在记录")
    return BatchDeleteJobsResponse(
        deleted_ids=deleted,
        skipped_running_ids=skipped_running,
        denied_or_missing_ids=denied_or_missing,
        deleted_count=len(deleted),
        message="，".join(parts) + "。",
    )


@router.get(
    "/jobs/{job_id}/artifacts",
    response_model=JobArtifactsResponse,
    operation_id="listJobArtifacts",
    summary="列出指定 job_id 生成的产物清单",
    tags=["产物获取"],
)
def list_job_artifacts(job_id: str, container: ContainerDep) -> JobArtifactsResponse:
    try:
        artifacts = container.queue.get_job_artifacts(job_id)
        return JobArtifactsResponse(job_id=job_id, artifacts=artifacts)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/jobs/{job_id}/artifacts/{filename}",
    operation_id="downloadJobArtifact",
    summary="按 job_id 获取或下载指定产物文件（PNG / MP4）",
    tags=["产物获取"],
)
def download_job_artifact(
    job_id: str,
    filename: str,
    container: ContainerDep,
    download: bool = Query(default=False),
) -> FileResponse:
    try:
        path, content_type = container.queue.resolve_artifact_path(job_id, filename)
        disposition = "attachment" if download else "inline"
        headers = None if download else {"Cache-Control": "public, max-age=31536000, immutable"}
        return FileResponse(
            path=path,
            media_type=content_type,
            filename=path.name,
            content_disposition_type=disposition,
            headers=headers,
        )
    except (JobNotFoundError, ArtifactNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/jobs/{job_id}/references/{filename}",
    operation_id="downloadJobReference",
    summary="获取或下载任务生成时所参考的输入素材（图片 / 视频 / 音频 / 视频封面）",
    tags=["产物获取"],
)
def download_job_reference(
    job_id: str,
    filename: str,
    container: ContainerDep,
    download: bool = Query(default=False),
) -> FileResponse:
    try:
        path, content_type = container.queue.resolve_reference_path(job_id, filename)
        disposition = "attachment" if download else "inline"
        headers = None if download else {"Cache-Control": "public, max-age=31536000, immutable"}
        return FileResponse(
            path=path,
            media_type=content_type,
            filename=path.name,
            content_disposition_type=disposition,
            headers=headers,
        )
    except (JobNotFoundError, ArtifactNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


def _resolve_authorized_artifact(
    container: ContainerDep,
    identity: ClientIdentityDep,
    job_id: str,
    filename: str,
    *,
    required_prefix: str,
    invalid_media_detail: str,
) -> Path:
    """校验任务访问权限、解析产物路径并验证 MIME 类型前缀。"""
    try:
        container.queue.assert_job_access(
            job_id,
            owner_id=identity.user_id,
            is_admin=identity.is_admin,
        )
        src_path, content_type = container.queue.resolve_artifact_path(job_id, filename)
    except (JobNotFoundError, ArtifactNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    if not content_type.startswith(required_prefix):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=invalid_media_detail,
        )
    return src_path


@router.post(
    "/jobs/{job_id}/artifacts/{filename}/remove-background",
    response_model=JobProgressSnapshot,
    operation_id="removeArtifactBackground",
    summary="对已有图片产物执行零 PyTorch ONNX CPU 一键去背景并输出透明通道 RGBA PNG",
    tags=["产物获取"],
)
async def remove_artifact_background(
    job_id: str,
    filename: str,
    container: ContainerDep,
    identity: ClientIdentityDep,
    body: RemoveBackgroundRequest | None = None,
) -> JobProgressSnapshot:
    req = body or RemoveBackgroundRequest()
    src_path = _resolve_authorized_artifact(
        container,
        identity,
        job_id,
        filename,
        required_prefix="image/",
        invalid_media_detail="一键去背景仅支持图片产物（PNG / JPG / WebP）。",
    )

    base_stem = src_path.stem
    for suffix in ("_transparent_ben2", "_transparent_birefnet", "_transparent"):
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
    out_path = src_path.parent / f"{base_stem}_transparent_{req.model}.png"

    prefer_gpu = not container.queue.busy and container.matting.cuda_available()
    try:
        result = await asyncio.to_thread(
            container.matting.remove_background,
            input_path,
            out_path,
            model=req.model,
            prefer_gpu=prefer_gpu,
            release_gpu_after=prefer_gpu,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"ONNX 去背景失败：{exc}",
        ) from exc

    return container.queue.register_derived_artifact(
        job_id,
        result.output_path,
        prepend=True,
        matting_meta={
            "matting_model": result.model,
            "matting_s": result.elapsed_s,
            "matting_provider": result.provider,
        },
    )


@router.post(
    "/jobs/{job_id}/artifacts/{filename}/interpolate",
    response_model=JobProgressSnapshot,
    operation_id="interpolateVideoArtifact",
    summary="对已有视频产物执行零 PyTorch ONNX GPU 2× 插帧（RIFE 4.25 Lite，24fps → 48fps）",
    tags=["产物获取"],
)
async def interpolate_video_artifact(
    job_id: str,
    filename: str,
    container: ContainerDep,
    identity: ClientIdentityDep,
    body: InterpolateVideoRequest | None = None,
) -> JobProgressSnapshot:
    req = body or InterpolateVideoRequest()
    src_path = _resolve_authorized_artifact(
        container,
        identity,
        job_id,
        filename,
        required_prefix="video/",
        invalid_media_detail="48fps 插帧仅支持视频产物（MP4）。",
    )

    base_stem = src_path.stem
    for suffix in ("_48fps", "_2x"):
        if base_stem.endswith(suffix):
            base_stem = base_stem[: -len(suffix)] or "output"
            break
    input_path = src_path
    if base_stem != src_path.stem:
        candidate = src_path.parent / f"{base_stem}.mp4"
        if candidate.is_file():
            input_path = candidate
    out_path = src_path.parent / f"{base_stem}_48fps.mp4"

    want_gpu = not container.queue.busy and container.rife.cuda_available()
    if want_gpu:
        free_gb = await asyncio.to_thread(probe_free_vram_gb)
        if free_gb is not None and free_gb < 2.5:
            await asyncio.to_thread(container.queue.release_idle_tela, mode="vram")

    try:
        result = await asyncio.to_thread(
            container.rife.interpolate_video,
            input_path,
            out_path,
            factor=req.factor,
            prefer_gpu=want_gpu,
            release_gpu_after=want_gpu,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"ONNX RIFE 视频插帧失败：{exc}",
        ) from exc

    return container.queue.register_derived_artifact(
        job_id,
        result.output_path,
        prepend=True,
        matting_meta={
            "rife_s": result.elapsed_s,
            "rife_provider": result.provider,
            "rife_fps": result.output_fps,
            "rife_frames": result.output_frames,
        },
    )


@router.post(
    "/jobs/{job_id}/artifacts/{filename}/upscale",
    response_model=JobProgressSnapshot,
    operation_id="upscaleJobArtifact",
    summary="对已有图片或视频产物执行零 PyTorch 原生 Tela 独立超分（SeedVR2 ×2 / RelayVSR ×2/×4）",
    tags=["产物获取"],
)
async def upscale_job_artifact(
    job_id: str,
    filename: str,
    container: ContainerDep,
    identity: ClientIdentityDep,
    body: UpscaleArtifactRequest | None = None,
) -> JobProgressSnapshot:
    req = body or UpscaleArtifactRequest()
    try:
        container.queue.assert_job_access(
            job_id,
            owner_id=identity.user_id,
            is_admin=identity.is_admin,
        )
        src_path, content_type = container.queue.resolve_artifact_path(job_id, filename)
    except (JobNotFoundError, ArtifactNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    if not (content_type.startswith("image/") or content_type.startswith("video/")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="独立超分仅支持图片（PNG / JPG / WebP）或视频（MP4）产物。",
        )

    if container.queue.busy:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="当前 GPU 正在执行生成任务，请等待队列空闲后再执行独立超分。",
        )

    input_path, out_path = resolve_upscale_paths(src_path, req.engine)
    need_vram = container.upscaler.min_free_vram_gb(req.engine)
    if container.hardware.effective_engine != EngineMode.MOCK:
        free_gb = await asyncio.to_thread(probe_free_vram_gb)
        if free_gb is not None and free_gb < need_vram:
            await asyncio.to_thread(container.queue.release_idle_tela, mode="vram")

    try:
        result = await asyncio.to_thread(
            container.upscaler.upscale_artifact,
            input_path,
            out_path,
            engine=req.engine,
            color_fix=req.color_fix,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Tela 独立超分失败：{exc}",
        ) from exc

    return container.queue.register_derived_artifact(
        job_id,
        result.output_path,
        prepend=True,
        matting_meta={
            "upscale_engine": result.engine,
            "upscale_scale": result.scale,
            "upscale_s": result.elapsed_s,
            "upscale_size": [result.width, result.height],
            "upscale_provider": result.provider,
        },
    )
