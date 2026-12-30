from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from functools import partial
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Response, status
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse

from h3_combo.benchmark import COMPARISONS
from h3_combo.benchmark_recipes import RecipeCatalog
from h3_combo.catalog import FeatureId, QualityPreset
from h3_combo.config import EngineMode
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
    BatchDeleteJobsRequest,
    BatchDeleteJobsResponse,
    BenchmarkRequest,
    JobArtifactsResponse,
    JobListResponse,
    JobOwnerSummary,
    JobProgressSnapshot,
    RemoveBackgroundRequest,
    TelaImageRequest,
    TelaVideoRequest,
)

router = APIRouter()


@router.get("/benchmarks/options", operation_id="listBenchmarkOptions", tags=["任务提交"])
def list_benchmark_options() -> RecipeCatalog:
    """返回纯 Tela 配方目录、推荐档位、显示标签及资料链接。"""
    return RecipeCatalog()


@router.get("/benchmarks/profiles", operation_id="listBenchmarkProfiles", tags=["任务提交"])
def list_benchmark_profiles() -> dict[str, tuple[str, ...]]:
    """获取可用的固定 Tela 对比测试方案及分组顺序。"""
    return COMPARISONS


@router.post(
    "/jobs/benchmark",
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitBenchmarkJob",
    summary="提交独占 GPU 的纯 Tela 固定方案或自定义组合对比测试",
    tags=["任务提交"],
)
def submit_benchmark_job(
    body: BenchmarkRequest, container: ContainerDep, identity: ClientIdentityDep
) -> JobProgressSnapshot:
    from h3_combo.benchmark_job import run_comparison

    if container.hardware.effective_engine != EngineMode.CUDA:
        raise HTTPException(status.HTTP_409_CONFLICT, "对比测试需要真实 CUDA 环境。")
    if body.combinations:
        count = len(body.combinations)
        feature_id = FeatureId.VIDEO_TELA
    else:
        cases = COMPARISONS[body.profile]
        count = len(cases)
        feature_id = FeatureId.IMAGE_T2I if cases[0] in ("I1", "ID") else FeatureId.VIDEO_TELA
    with model_admission(container):
        try:
            return container.queue.submit_job(
                feature_id=feature_id,
                owner_id=identity.user_id,
                payload={
                    "benchmark_profile": body.profile,
                    "runs": body.runs,
                    "prompt_mode": body.prompt_mode,
                    "steps": count * body.runs,
                },
                benchmark=partial(
                    run_comparison,
                    body.profile,
                    body.runs,
                    container.hardware,
                    prompt_mode=body.prompt_mode,
                    prompts=body.prompts,
                    combinations=body.combinations,
                    resolution=body.resolution,
                ),
            )
        except BenchmarkBusyError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


def _check_tela_variation(
    container: ContainerDep, strength: int, *, is_ideogram: bool = False
) -> None:
    if is_ideogram and 0 < strength < 100:
        raise HTTPException(409, "Ideogram 4.6 暂不支持中间 SLERP 随机度，请选择 0% 或 100%")
    if (
        container.hardware.effective_engine == EngineMode.CUDA
        and 0 < strength < 100
        and (container.hardware.sm_major, container.hardware.sm_minor) != (8, 9)
    ):
        raise HTTPException(409, "中间随机程度需要 SM 8.9 显卡（如 L4），当前支持 0% 或 100%")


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
    """按同一配方提交 1～10 张独立 PNG（支持 MiniMax H3-Image 与 Ideogram 4.6 dev）。"""
    recipe = body.resolved_recipe
    is_ideogram = recipe.model == "ideogram-4.6"
    _check_tela_variation(container, body.variation_strength, is_ideogram=is_ideogram)

    ref_paths = (
        resolve_assets_or_404(container, body.reference_asset_ids)
        if body.reference_asset_ids
        else []
    )
    eff_width = 0 if body.match_ref_size else body.width
    eff_height = 0 if body.match_ref_size else body.height

    pixels, longest = body.width * body.height, max(body.width, body.height)
    preset = QualityPreset.IMG_1K
    if pixels >= 9_000_000 or longest >= 3072:
        preset = QualityPreset.IMG_4K
    elif pixels >= 2_500_000 or longest >= 1600:
        preset = QualityPreset.IMG_2K

    feature_id = FeatureId.IMAGE_IDEOGRAM if is_ideogram else FeatureId.IMAGE_T2I
    with model_admission(container, tela=True):
        try:
            return [
                container.queue.submit_job(
                    feature_id=feature_id,
                    owner_id=identity.user_id,
                    quality_preset=preset,
                    tela_recipe=recipe,
                    payload={
                        "prompt": body.prompt,
                        **noise,
                        "width": eff_width,
                        "height": eff_height,
                        "steps": body.resolved_steps,
                        "match_ref_size": body.match_ref_size,
                        "ref_count": len(ref_paths),
                        "reference_image_paths": ref_paths,
                        "remove_background": body.remove_background,
                        "matting_model": body.matting_model,
                    },
                )
                for noise in body.noise_batch(body.count)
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
    """提交 1～4 条纯 Tela 视频任务，覆盖 t2v、fl2va 首尾帧图生与 ref2va 多图/视频参考。"""
    _check_tela_variation(container, body.variation_strength)
    recipe = body.resolved_recipe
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

    with model_admission(container, tela=True):
        try:
            return [
                container.queue.submit_job(
                    feature_id=FeatureId.VIDEO_TELA,
                    owner_id=identity.user_id,
                    quality_preset=preset,
                    tela_recipe=recipe,
                    payload={
                        "prompt": body.prompt,
                        "mode": body.mode,
                        **noise,
                        "width": width,
                        "height": height,
                        "duration_sec": body.duration_sec,
                        "steps": body.resolved_steps,
                        "generate_audio": body.generate_audio,
                        "audio_mode": body.audio_mode,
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
                    },
                )
                for noise in body.noise_batch(body.count)
            ]
        except BenchmarkBusyError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@router.get(
    "/jobs",
    response_model=JobListResponse,
    operation_id="listJobs",
    summary="按用户身份查询本人与公开任务，或凭管理员密钥查看全部用户产物",
    tags=["进度监控"],
)
def list_jobs(
    container: ContainerDep,
    identity: ClientIdentityDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    owner_id: Annotated[str | None, Query()] = None,
    modality: Annotated[Literal["all", "image", "video"], Query()] = "all",
    job_status: Annotated[JobStatus | None, Query(alias="status")] = None,
) -> JobListResponse:
    if identity.is_admin:
        snapshots, total, owner_stats = container.queue.list_jobs(
            owner_id=owner_id,
            include_all=True,
            modality=modality,
            status_filter=job_status,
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
        modality=modality,
        status_filter=job_status,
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
def cancel_job(job_id: str, container: ContainerDep) -> JobProgressSnapshot:
    try:
        return container.queue.cancel_job(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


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

    if not content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="一键去背景仅支持图片产物（PNG / JPG / WebP）。",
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

    try:
        result = await asyncio.to_thread(
            container.matting.remove_background,
            input_path,
            out_path,
            model=req.model,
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
