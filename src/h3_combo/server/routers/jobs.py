from __future__ import annotations

from collections.abc import AsyncIterator
from functools import partial
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse

from h3_combo.benchmark import COMPARISONS
from h3_combo.benchmark_recipes import RecipeCatalog
from h3_combo.catalog import FEATURES, FeatureId, QualityPreset
from h3_combo.config import EngineMode
from h3_combo.pipelines import plan_long_video_segments
from h3_combo.scheduler import (
    ArtifactNotFoundError,
    FeatureDrainingError,
    FeatureLoadingError,
    JobNotFoundError,
    JobStatus,
    ModelNotLoadedError,
)
from h3_combo.scheduler.queue import BenchmarkBusyError
from h3_combo.server.deps import (
    ClientIdentityDep,
    ContainerDep,
    build_image_job_payload,
    model_admission,
    resolve_assets_or_404,
    resolve_image_feature_and_validate,
    resolve_loras_or_404,
)
from h3_combo.server.lora_presets import TURBO_STEPS
from h3_combo.server.schemas import (
    BenchmarkRequest,
    ImageEditRequest,
    ImageGenerateRequest,
    JobArtifactsResponse,
    JobListResponse,
    JobOwnerSummary,
    JobProgressSnapshot,
    TelaImageRequest,
    TelaVideoRequest,
    VideoEditRequest,
    VideoGenerateRequest,
    VideoUpscaleRequest,
)

router = APIRouter()


@router.get("/benchmarks/options", operation_id="listBenchmarkOptions", tags=["任务提交"])
def list_benchmark_options() -> RecipeCatalog:
    """返回有公开数据的阶段组合、显示名称及资料链接。"""
    return RecipeCatalog()


@router.get("/benchmarks/profiles", operation_id="listBenchmarkProfiles", tags=["任务提交"])
def list_benchmark_profiles() -> dict[str, tuple[str, ...]]:
    """获取可用的固定 Tela 测试方案及分组顺序。"""
    return COMPARISONS


@router.post(
    "/jobs/benchmark",
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitBenchmarkJob",
    summary="提交独占 GPU 的固定方案或自定义视频组合测试",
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
        baseline = (
            FeatureId.VIDEO_FLASH_FL2VA
            if body.combinations[0].model == "hyperflow"
            else FeatureId.VIDEO_PRUNED_FL2VA
        )
    else:
        cases = COMPARISONS[body.profile]
        count = len(cases)
        baseline = {"I0": FeatureId.IMAGE_T2I, "C0": FeatureId.VIDEO_PRUNED_FL2VA}.get(
            cases[0], FeatureId.VIDEO_FLASH_FL2VA
        )
    with model_admission(container):
        prefetch = container.prefetcher.get_status()
        if container.loader.busy or prefetch.active or prefetch.queued_features:
            raise HTTPException(status.HTTP_409_CONFLICT, "请等待模型加载和预下载完成。")
        try:
            return container.queue.submit_job(
                feature_id=baseline,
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


@router.post(
    "/jobs/image/generate",
    response_model=JobProgressSnapshot,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitImageGenerateJob",
    summary="提交图像生成任务（H3-Image / Qwen-Image 2.1 / FLUX.3 Klein）",
    tags=["任务提交"],
)
def submit_image_generate_job(
    body: ImageGenerateRequest,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> JobProgressSnapshot:
    """提交图像生成任务（H3-Image / Qwen-Image 2.1 / FLUX.3 Klein）。"""
    target_feature, prompt_clean = resolve_image_feature_and_validate(
        body, is_edit=False, ref_count=0
    )
    payload = build_image_job_payload(
        container,
        body,
        target_feature=target_feature,
        prompt_clean=prompt_clean,
    )
    try:
        return container.queue.submit_job(
            feature_id=target_feature,
            payload=payload,
            quality_preset=body.quality_preset,
            owner_id=identity.user_id,
        )
    except (ModelNotLoadedError, FeatureLoadingError, FeatureDrainingError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/jobs/image/edit",
    response_model=JobProgressSnapshot,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitImageEditJob",
    summary="提交多图参考编辑 / 透明抠图 / 坐标框精准编辑任务",
    tags=["任务提交"],
)
def submit_image_edit_job(
    body: ImageEditRequest,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> JobProgressSnapshot:
    """提交多图参考编辑任务（H3-Image / Qwen-Image 2.1 / FLUX.3 Klein）。"""
    ref_paths = resolve_assets_or_404(container, body.reference_asset_ids)
    target_feature, prompt_clean = resolve_image_feature_and_validate(
        body, is_edit=True, ref_count=len(ref_paths)
    )
    payload = build_image_job_payload(
        container,
        body,
        target_feature=target_feature,
        prompt_clean=prompt_clean,
        ref_paths=ref_paths,
    )
    try:
        return container.queue.submit_job(
            feature_id=target_feature,
            payload=payload,
            quality_preset=body.quality_preset,
            owner_id=identity.user_id,
        )
    except (ModelNotLoadedError, FeatureLoadingError, FeatureDrainingError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


def _check_tela_variation(container: ContainerDep, strength: int) -> None:
    if 0 < strength < 100 and (
        container.hardware.sm_major,
        container.hardware.sm_minor,
    ) != (8, 9):
        raise HTTPException(409, "中间随机程度需要 SM 8.9 显卡（如 L4），当前支持 0% 或 100%")


@router.post(
    "/jobs/image/tela", status_code=202, operation_id="submitTelaImages", tags=["任务提交"]
)
def submit_tela_images(
    body: TelaImageRequest, container: ContainerDep, identity: ClientIdentityDep
) -> list[JobProgressSnapshot]:
    """按同一组合提交 1～10 张独立 PNG，省略组合时使用对应尺寸的极速档。"""
    if container.hardware.effective_engine != EngineMode.CUDA:
        raise HTTPException(409, "Tela 生图需要真实 CUDA 环境。")
    _check_tela_variation(container, body.variation_strength)
    pixels, longest = body.width * body.height, max(body.width, body.height)
    preset = QualityPreset.IMG_1K
    if pixels >= 9_000_000 or longest >= 3072:
        preset = QualityPreset.IMG_4K
    elif pixels >= 2_500_000 or longest >= 1600:
        preset = QualityPreset.IMG_2K
    with model_admission(container, tela=True):
        prefetch = container.prefetcher.get_status()
        if container.loader.busy or prefetch.active or prefetch.queued_features:
            raise HTTPException(409, "请等待模型加载和预下载完成。")
        try:
            return [
                container.queue.submit_job(
                    feature_id=FeatureId.IMAGE_T2I,
                    owner_id=identity.user_id,
                    quality_preset=preset,
                    video_duration_sec=0,
                    tela_recipe=body.resolved_recipe,
                    payload={
                        "prompt": body.prompt,
                        **noise,
                        "width": body.width,
                        "height": body.height,
                        "steps": 6,
                        "guidance_scale": 1.0,
                    },
                )
                for noise in body.noise_batch(body.count)
            ]
        except BenchmarkBusyError as exc:
            raise HTTPException(409, str(exc)) from exc


@router.post(
    "/jobs/video/tela",
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitTelaVideo",
    summary="提交 Tela 连续文生视频任务",
    tags=["任务提交"],
)
def submit_tela_video(
    body: TelaVideoRequest, container: ContainerDep, identity: ClientIdentityDep
) -> JobProgressSnapshot:
    if container.hardware.effective_engine != EngineMode.CUDA:
        raise HTTPException(409, "Tela 视频需要真实 CUDA 环境。")
    _check_tela_variation(container, body.variation_strength)
    width, height = (1280, 768) if body.resolution == "720p" else (832, 480)
    with model_admission(container, tela=True):
        prefetch = container.prefetcher.get_status()
        if container.loader.busy or prefetch.active or prefetch.queued_features:
            raise HTTPException(409, "请等待模型加载和预下载完成。")
        try:
            return container.queue.submit_job(
                feature_id=FeatureId.VIDEO_PRUNED_FL2VA,
                owner_id=identity.user_id,
                quality_preset=QualityPreset(body.resolution),
                tela_recipe=body.recipe,
                payload={
                    "prompt": body.prompt,
                    **body.noise_batch(1)[0],
                    "width": width,
                    "height": height,
                    "duration_sec": 5,
                    "steps": body.recipe.steps,
                    "guidance_scale": 1.0,
                    "generate_audio": True,
                },
            )
        except BenchmarkBusyError as exc:
            raise HTTPException(409, str(exc)) from exc


@router.post(
    "/jobs/video/generate",
    response_model=JobProgressSnapshot,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitVideoGenerateJob",
    summary="提交视频生成任务（MiniMax-H3 FL2VA / Wan 2.2 A14B，按原生能力自动切段）",
    tags=["任务提交"],
)
def submit_video_generate_job(
    body: VideoGenerateRequest,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> JobProgressSnapshot:
    """支持 H3 FL2VA（14B/20B/33B）与 Wan 2.2 A14B（T2V/I2V MoE）视频生成。"""
    allowed_variants = (
        FeatureId.VIDEO_FLASH_FL2VA,
        FeatureId.VIDEO_PRUNED_FL2VA,
        FeatureId.VIDEO_PRO_FL2VA,
        FeatureId.VIDEO_WAN22_T2V_A14B,
        FeatureId.VIDEO_WAN22_I2V_A14B,
    )
    if body.model_variant not in allowed_variants:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "model_variant 必须为 video_flash_fl2va / video_pruned_fl2va / "
                "video_pro_fl2va / video_wan22_t2v_a14b / video_wan22_i2v_a14b 之一。"
            ),
        )
    spec = FEATURES[body.model_variant]
    if body.model_variant == FeatureId.VIDEO_WAN22_I2V_A14B and not body.first_frame_asset_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Wan 2.2 I2V A14B 图生视频必须提供首帧图片（纯文字生成请切换至 Wan 2.2 T2V A14B）。"
            ),
        )
    if not spec.supports_long_video and body.duration_sec > spec.native_max_duration_sec:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"{spec.display_name} 单次原生最长支持 {spec.native_max_duration_sec:g}s，"
                "不支持自动分段续写。"
            ),
        )
    first_path = (
        resolve_assets_or_404(container, (body.first_frame_asset_id,))[0]
        if body.first_frame_asset_id
        else None
    )
    last_path = (
        resolve_assets_or_404(container, (body.last_frame_asset_id,))[0]
        if body.last_frame_asset_id
        else None
    )
    resolved_loras = resolve_loras_or_404(container, body.loras)
    segments = (
        plan_long_video_segments(
            body.duration_sec,
            chunk_sec=spec.native_max_duration_sec,
            min_segment_sec=spec.native_min_duration_sec,
        )
        if spec.supports_long_video and body.duration_sec > spec.native_max_duration_sec
        else ()
    )
    is_wan22 = body.model_variant in (
        FeatureId.VIDEO_WAN22_T2V_A14B,
        FeatureId.VIDEO_WAN22_I2V_A14B,
    )
    use_wan_lightning = bool(body.wan_lightning) and is_wan22
    turbo = [
        TURBO_STEPS[(item.repo_or_path.strip(), item.weight_name)]
        for item in body.loras
        if (item.repo_or_path.strip(), item.weight_name) in TURBO_STEPS
    ]
    steps = body.steps or spec.default_steps
    guidance = body.guidance_scale or spec.default_guidance_scale
    if turbo:
        if len(turbo) != 1 or body.model_variant not in (
            FeatureId.VIDEO_PRUNED_FL2VA,
            FeatureId.VIDEO_PRO_FL2VA,
        ):
            raise HTTPException(422, "仅 20B/33B FL2VA 可选择一个 H3 Turbo 加速插件。")
        if body.steps not in (None, turbo[0]) or body.guidance_scale not in (None, 1.0):
            raise HTTPException(422, f"当前 Turbo 预设要求 {turbo[0]} 步、CFG 1.0。")
        steps, guidance = turbo[0], 1.0
    elif use_wan_lightning:
        steps, guidance = body.steps or 4, 1.0
    budget_dur = segments[0] if segments else body.duration_sec
    effective_audio = body.generate_audio and spec.supports_audio
    try:
        return container.queue.submit_job(
            feature_id=body.model_variant,
            payload={
                "prompt": body.prompt,
                "negative_prompt": body.negative_prompt,
                "first_frame_path": first_path,
                "last_frame_path": last_path,
                "loras": resolved_loras,
                "width": body.width,
                "height": body.height,
                "duration_sec": body.duration_sec,
                "steps": steps,
                "guidance_scale": guidance,
                "h3_turbo": bool(turbo),
                "creativity": round(float(body.creativity), 3),
                "generate_audio": effective_audio,
                "wan_lightning": use_wan_lightning,
                "seed": body.seed,
            },
            quality_preset=body.quality_preset,
            video_duration_sec=budget_dur,
            priority=body.priority,
            segment_durations=segments,
            owner_id=identity.user_id,
        )
    except (ModelNotLoadedError, FeatureLoadingError, FeatureDrainingError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/jobs/video/edit",
    response_model=JobProgressSnapshot,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitVideoEditJob",
    summary="提交 H3 Ref2VA 多参考编辑或 Viggle 换角/重拍任务",
    tags=["任务提交"],
)
def submit_video_edit_job(
    body: VideoEditRequest,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> JobProgressSnapshot:
    """支持 Ref2VA（14B/20B/33B）、Viggle Animate（免文字换角）与 Viggle Remake 重拍。"""
    allowed_variants = (
        FeatureId.VIDEO_FLASH_REF2VA,
        FeatureId.VIDEO_PRUNED_REF2VA,
        FeatureId.VIDEO_PRO_REF2VA,
        FeatureId.VIDEO_VIGGLE_ANIMATE,
        FeatureId.VIDEO_VIGGLE_REMAKE,
    )
    if body.model_variant not in allowed_variants:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "model_variant 必须为 video_flash_ref2va / video_pruned_ref2va / "
                "video_pro_ref2va / video_viggle_animate / video_viggle_remake 之一。"
            ),
        )

    prompt_clean = body.prompt.strip()
    if body.lip_sync_mode:
        if body.model_variant not in (
            FeatureId.VIDEO_FLASH_REF2VA,
            FeatureId.VIDEO_PRUNED_REF2VA,
            FeatureId.VIDEO_PRO_REF2VA,
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="对口型口播/唱歌模式需选用 Ref2VA（14B/20B/33B）模型。",
            )
        if not body.reference_image_asset_ids or not body.reference_audio_asset_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="对口型口播/唱歌模式必须同时提供人物照片与人声/歌曲音频。",
            )
        if not prompt_clean:
            prompt_clean = (
                "人物正对镜头自然开口说话或演唱，唇形节奏与参考音频精准同步，"
                "伴随真实眨眼、呼吸起伏与自然微表情，镜头稳定，电影级清晰人像。"
            )
        else:
            prompt_clean = f"{prompt_clean}。保持人物唇形与参考人声精准同步，自然微表情与眼神交流。"
    elif body.model_variant == FeatureId.VIDEO_VIGGLE_ANIMATE:
        if not body.reference_image_asset_ids or not body.reference_video_asset_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Viggle Animate 角色换人必须同时提供原动作视频与目标角色图片。",
            )
    elif body.model_variant == FeatureId.VIDEO_VIGGLE_REMAKE:
        if not body.reference_video_asset_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Viggle Remake 全景重拍必须提供原视频。",
            )
        if not prompt_clean and not body.reference_image_asset_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Viggle Remake 请至少填写修改描述或上传目标替换参考图。",
            )
    else:
        if not prompt_clean:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="请填写视频编辑提示词。",
            )
        if not (
            body.reference_image_asset_ids
            or body.reference_video_asset_ids
            or body.reference_audio_asset_ids
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="请至少提供一个参考图片、参考视频或参考音频的 asset_id。",
            )

    spec = FEATURES[body.model_variant]
    img_paths = resolve_assets_or_404(container, body.reference_image_asset_ids)
    if any((item.repo_or_path.strip(), item.weight_name) in TURBO_STEPS for item in body.loras):
        raise HTTPException(422, "FL2VA Turbo 预设不适用于参考编辑任务。")
    vid_paths = resolve_assets_or_404(container, body.reference_video_asset_ids)
    aud_paths = resolve_assets_or_404(container, body.reference_audio_asset_ids)
    resolved_loras = resolve_loras_or_404(container, body.loras)
    try:
        return container.queue.submit_job(
            feature_id=body.model_variant,
            payload={
                "prompt": prompt_clean,
                "negative_prompt": body.negative_prompt,
                "reference_image_paths": img_paths,
                "reference_video_paths": vid_paths,
                "reference_audio_paths": aud_paths,
                "lip_sync_mode": body.lip_sync_mode,
                "loras": resolved_loras,
                "width": body.width,
                "height": body.height,
                "duration_sec": body.duration_sec,
                "steps": body.steps if body.steps is not None else spec.default_steps,
                "guidance_scale": (
                    body.guidance_scale
                    if body.guidance_scale is not None
                    else spec.default_guidance_scale
                ),
                "creativity": round(float(body.creativity), 3),
                "generate_audio": body.generate_audio,
                "seed": body.seed,
            },
            quality_preset=body.quality_preset,
            video_duration_sec=body.duration_sec,
            owner_id=identity.user_id,
        )
    except (ModelNotLoadedError, FeatureLoadingError, FeatureDrainingError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/jobs/video/upscale",
    response_model=JobProgressSnapshot,
    status_code=status.HTTP_202_ACCEPTED,
    operation_id="submitVideoUpscaleJob",
    summary="两阶段高清精修（基于已有视频零上传进行 20B/33B 高清重绘）",
    tags=["任务提交"],
)
def submit_video_upscale_job(
    body: VideoUpscaleRequest,
    container: ContainerDep,
    identity: ClientIdentityDep,
) -> JobProgressSnapshot:
    """零上传复用已有视频产物，交由 20B 或 33B 主力模型执行二次高清细节精修。"""
    if body.target_variant not in (
        FeatureId.VIDEO_PRUNED_FL2VA,
        FeatureId.VIDEO_PRO_FL2VA,
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="高清精修仅支持 video_pruned_fl2va（20B）或 video_pro_fl2va（33B）。",
        )
    try:
        src_path, _ = container.queue.resolve_artifact_path(
            body.source_job_id,
            body.filename,
        )
    except (JobNotFoundError, ArtifactNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    spec = FEATURES[body.target_variant]
    refine_prompt = body.prompt.strip() or (
        "电影级高清画质精修，忠实保留原视频构图、主体外观与镜头动态，"
        "强化纹理细节、皮肤材质、边缘锐度与自然立体声场。"
    )
    try:
        return container.queue.submit_job(
            feature_id=body.target_variant,
            payload={
                "prompt": refine_prompt,
                "negative_prompt": "",
                "upscale_source_video_path": str(src_path),
                "denoise_strength": body.denoise_strength,
                "width": body.target_width,
                "height": body.target_height,
                "duration_sec": body.duration_sec,
                "steps": body.steps if body.steps is not None else spec.default_steps,
                "guidance_scale": spec.default_guidance_scale,
                "generate_audio": body.generate_audio,
                "seed": body.seed,
            },
            quality_preset=body.quality_preset,
            video_duration_sec=body.duration_sec,
            owner_id=identity.user_id,
        )
    except (ModelNotLoadedError, FeatureLoadingError, FeatureDrainingError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get(
    "/jobs",
    response_model=JobListResponse,
    operation_id="listJobs",
    summary="按用户身份查询本人任务，或凭管理员密钥查看全部用户产物",
    tags=["进度监控"],
)
def list_jobs(
    container: ContainerDep,
    identity: ClientIdentityDep,
    limit: Annotated[int, Query(ge=1, le=200, description="单页返回条数上限。")] = 50,
    offset: Annotated[int, Query(ge=0, description="分页偏移量。")] = 0,
    owner_id: Annotated[
        str | None,
        Query(description="仅管理员生效：按指定用户 ID 筛选（__legacy__ 表示历史未标记）。"),
    ] = None,
    modality: Annotated[
        Literal["all", "image", "video"],
        Query(description="按产物类型筛选：all / image / video。"),
    ] = "all",
    job_status: Annotated[
        JobStatus | None,
        Query(alias="status", description="可选：按任务状态筛选。"),
    ] = None,
) -> JobListResponse:
    """普通用户仅返回归属本人的任务；管理员密钥校验通过后可查看并筛选所有用户产物。"""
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
                    "历史未标记"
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
    """根据 job_id 查询任务状态、当前阶段、去噪步数、进度百分比、排队位次与产物清单。"""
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
    """建立 Server-Sent Events 长连接，实时推送指定 job_id 的执行进度，到达终态自动关闭。"""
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
    """按 job_id 取消尚未执行或正在去噪中的任务。"""
    try:
        return container.queue.cancel_job(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/jobs/{job_id}/artifacts",
    response_model=JobArtifactsResponse,
    operation_id="listJobArtifacts",
    summary="列出指定 job_id 生成的产物清单",
    tags=["产物获取"],
)
def list_job_artifacts(job_id: str, container: ContainerDep) -> JobArtifactsResponse:
    """严格按 job_id 返回该任务产出的文件元信息，防止多用户产物显示混乱。"""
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
    download: bool = Query(
        default=False,
        description=(
            "为 true 时返回 Content-Disposition: attachment 强制触发浏览器下载；"
            "默认 false 返回 inline，便于在新标签页直接预览图片与视频。"
        ),
    ),
) -> FileResponse:
    """严格按 job_id 与文件名返回对应产物文件，禁止跨任务访问。"""
    try:
        path, content_type = container.queue.resolve_artifact_path(job_id, filename)
        disposition = "attachment" if download else "inline"
        return FileResponse(
            path=path,
            media_type=content_type,
            filename=path.name,
            content_disposition_type=disposition,
        )
    except (JobNotFoundError, ArtifactNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
