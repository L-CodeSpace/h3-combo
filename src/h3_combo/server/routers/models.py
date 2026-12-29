from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response, status

from h3_combo.catalog import ComponentId, FeatureId
from h3_combo.scheduler import (
    BudgetExceededError,
    FeatureBusyError,
    FeatureDrainingError,
    FeatureLifecycleState,
    FeatureLoadingError,
    PrefetchBusyError,
    build_features_readiness,
    plan_smart_load,
)
from h3_combo.server.deps import ContainerDep, ensure_cuda_feature_supported, model_admission
from h3_combo.server.schemas import (
    BudgetSnapshot,
    ComponentTierRequest,
    ComponentTierResponse,
    DryRunRequest,
    DryRunResult,
    FeatureLoadRequest,
    FeatureRuntimeInfo,
    FeaturesReadinessSnapshot,
    FeatureUnloadRequest,
    MaintenanceDemoteAllResponse,
    MaintenanceUnloadIdleResponse,
    MaintenanceUnloadRequest,
    PrefetchStatus,
    QualityContextRequest,
    SmartLoadExecuteResponse,
    SmartLoadPlan,
    SmartLoadRequest,
    UnloadResult,
)

router = APIRouter(tags=["模型与资源预算"])


@router.get(
    "/models/budget",
    response_model=BudgetSnapshot,
    operation_id="getModelsBudget",
    summary="查看显存/内存负载预算与模型状态池",
)
def get_models_budget(container: ContainerDep) -> BudgetSnapshot:
    """返回双进度条资源预算快照、共享底座节省量、组件引用计数以及全部功能的生命周期状态。"""
    return container.queue.get_budget_snapshot()


@router.get(
    "/models/readiness",
    response_model=FeaturesReadinessSnapshot,
    operation_id="getModelsReadiness",
    summary="查询面向普通用户的人话模型就绪清单与下载后预计载入耗时",
)
def get_models_readiness(container: ContainerDep) -> FeaturesReadinessSnapshot:
    """返回各模型是否可立即使用、需下载体积（耗时另算）及下载后的切换/载入耗时。"""
    pending_map, running_map = container.queue.get_feature_job_counts()
    return build_features_readiness(
        container.manager,
        container.prefetcher,
        pending_by_feature=pending_map,
        running_by_feature=running_map,
    )


@router.get(
    "/models/prefetch/status",
    response_model=PrefetchStatus,
    operation_id="getPrefetchStatus",
    summary="查询独立后台预下载通道的实时进度",
)
def get_prefetch_status(container: ContainerDep) -> PrefetchStatus:
    """查看当前单任务后台预下载通道的进度、网速与已下载体积。"""
    return container.prefetcher.get_status()


@router.post(
    "/models/features/{feature_id}/prefetch",
    response_model=PrefetchStatus,
    operation_id="prefetchFeatureWeights",
    summary="提前后台下载指定功能的模型权重到磁盘缓存（0 显存，与生成不冲突）",
)
def prefetch_feature_weights(
    feature_id: FeatureId,
    response: Response,
    container: ContainerDep,
) -> PrefetchStatus:
    """单任务后台预下载权重到本地缓存目录，不占用显存/内存、不打断正在生成的任务。"""
    ensure_cuda_feature_supported(container, feature_id)
    budget_snap = container.queue.get_budget_snapshot()
    loaded_cids = {c.component_id for c in budget_snap.budget.components}
    try:
        with model_admission(container):
            prefetch_status, started_async = container.prefetcher.start_prefetch(
                feature_id,
                loaded_components=loaded_cids,
            )
    except PrefetchBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    response.status_code = status.HTTP_202_ACCEPTED if started_async else status.HTTP_200_OK
    return prefetch_status


@router.put(
    "/models/budget/quality",
    response_model=BudgetSnapshot,
    operation_id="updateQualityContext",
    summary="切换预算画质与视频时长档位",
)
def update_quality_context(
    body: QualityContextRequest,
    container: ContainerDep,
) -> BudgetSnapshot:
    """联动调整分辨率与视频时长档位，实时重算运行时峰值激活显存预算。"""
    container.manager.set_quality_context(body.quality_preset, body.video_duration_sec)
    return container.queue.get_budget_snapshot()


@router.post(
    "/models/budget/dry-run",
    response_model=DryRunResult,
    operation_id="dryRunModelLoad",
    summary="预计算（Dry-Run）加载某功能的资源增量",
)
def dry_run_model_load(body: DryRunRequest, container: ContainerDep) -> DryRunResult:
    """不真正加载权重，提前试算开启指定功能后的显存/内存增量、是否超限与优化建议。"""
    return container.manager.dry_run_load(
        body.feature_id,
        target_tier=body.target_tier,
        quant_mode=body.quant_mode,
        quality_preset=body.quality_preset,
        video_duration_sec=body.video_duration_sec,
    )


@router.post(
    "/models/smart-load/plan",
    response_model=SmartLoadPlan,
    operation_id="planSmartModelLoad",
    summary="智能载入预演规划（LRU 级联腾挪，供前端模态框展示）",
)
def plan_smart_model_load(
    body: SmartLoadRequest,
    container: ContainerDep,
) -> SmartLoadPlan:
    """按上次使用时间（LRU）生成智能腾挪方案。"""
    ensure_cuda_feature_supported(container, body.feature_id)
    pending_map, running_map = container.queue.get_feature_job_counts()
    return plan_smart_load(
        container.manager,
        body.feature_id,
        pending_by_feature=pending_map,
        running_by_feature=running_map,
        quality_preset=body.quality_preset,
        video_duration_sec=body.video_duration_sec,
    )


@router.post(
    "/models/smart-load/execute",
    response_model=SmartLoadExecuteResponse,
    operation_id="executeSmartModelLoad",
    summary="确认执行智能载入与 LRU 自动卸载",
)
def execute_smart_model_load(
    body: SmartLoadRequest,
    response: Response,
    container: ContainerDep,
) -> SmartLoadExecuteResponse:
    """执行智能载入方案：自动将最久未用旧模型卸载至硬盘，有队列时先排空后再载入新功能。"""
    ensure_cuda_feature_supported(container, body.feature_id)
    pending_map, running_map = container.queue.get_feature_job_counts()
    plan = plan_smart_load(
        container.manager,
        body.feature_id,
        pending_by_feature=pending_map,
        running_by_feature=running_map,
        quality_preset=body.quality_preset,
        video_duration_sec=body.video_duration_sec,
    )
    try:
        with model_admission(container):
            info, is_async = container.loader.enqueue_smart_load(
                plan,
                container.queue,
                quality_preset=body.quality_preset,
                video_duration_sec=body.video_duration_sec,
            )
        response.status_code = status.HTTP_202_ACCEPTED if is_async else status.HTTP_200_OK
    except (FeatureDrainingError, BudgetExceededError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    else:
        return SmartLoadExecuteResponse(
            feature=info,
            plan=plan,
            async_loading=is_async,
        )


@router.post(
    "/models/features/{feature_id}/load",
    response_model=FeatureRuntimeInfo,
    operation_id="loadFeature",
    summary="异步加载指定 H3 功能到显存或内存",
)
def load_feature(
    feature_id: FeatureId,
    response: Response,
    container: ContainerDep,
    body: FeatureLoadRequest | None = None,
) -> FeatureRuntimeInfo:
    """校验硬上限预算后推入后台串行加载队列（202 Accepted，状态为 LOADING）。"""
    ensure_cuda_feature_supported(container, feature_id)
    req = body or FeatureLoadRequest()
    try:
        with model_admission(container):
            info, is_async = container.loader.enqueue_load(
                feature_id,
                target_tier=req.target_tier,
                quant_mode=req.quant_mode,
                quality_preset=req.quality_preset,
                video_duration_sec=req.video_duration_sec,
            )
        response.status_code = status.HTTP_202_ACCEPTED if is_async else status.HTTP_200_OK
    except FeatureDrainingError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except BudgetExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": str(exc),
                "vram_required_gb": exc.vram_required_gb,
                "vram_limit_gb": exc.vram_limit_gb,
                "ram_required_gb": exc.ram_required_gb,
                "ram_limit_gb": exc.ram_limit_gb,
                "suggestions": list(exc.suggestions),
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    else:
        return info


@router.post(
    "/models/features/{feature_id}/unload",
    response_model=UnloadResult,
    operation_id="unloadFeature",
    summary="安全卸载功能（存在队列时自动排空后再卸载）",
)
def unload_feature(
    feature_id: FeatureId,
    response: Response,
    container: ContainerDep,
    body: FeatureUnloadRequest | None = None,
) -> UnloadResult:
    """空闲时立即释放（200）；存在排队或运行任务时置为 DRAINING 等待跑完后释放（202）。"""
    req = body or FeatureUnloadRequest()
    try:
        result = container.queue.request_unload_feature(
            feature_id,
            release_pinned=req.release_pinned,
        )
    except FeatureLoadingError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if result.state == FeatureLifecycleState.DRAINING:
        response.status_code = status.HTTP_202_ACCEPTED
    else:
        response.status_code = status.HTTP_200_OK
    return result


@router.post(
    "/models/maintenance/demote-all-vram",
    response_model=MaintenanceDemoteAllResponse,
    operation_id="demoteAllIdleVramToRam",
    summary="手动兜底：一键将所有空闲显存模型降级到内存热待命",
)
def demote_all_idle_vram_to_ram(
    container: ContainerDep,
) -> MaintenanceDemoteAllResponse:
    """快速清空显存并将空闲模型保留在内存热待命；安全跳过正在 GPU 上执行的组件。"""
    demoted, skipped = container.manager.demote_all_idle_vram_to_ram(
        busy_components=container.queue.busy_components(),
    )
    msg = (
        f"已将 {len(demoted)} 个空闲组件降级到内存热待命"
        if demoted
        else "当前没有可降级的空闲显存组件"
    )
    if skipped:
        msg += f"（已安全跳过 {len(skipped)} 个运行中组件）"
    return MaintenanceDemoteAllResponse(
        demoted_components=demoted,
        skipped_busy_components=skipped,
        message=msg + "。",
    )


@router.post(
    "/models/maintenance/unload-idle",
    response_model=MaintenanceUnloadIdleResponse,
    operation_id="unloadAllIdleFeatures",
    summary="手动兜底：一键卸载全部空闲模型到硬盘释放显存与内存",
)
def unload_all_idle_features(
    container: ContainerDep,
    body: MaintenanceUnloadRequest | None = None,
) -> MaintenanceUnloadIdleResponse:
    """一键释放所有无排队/运行任务的空闲功能到硬盘。"""
    req = body or MaintenanceUnloadRequest()
    pending_map, running_map = container.queue.get_feature_job_counts()
    tela_released = container.queue.release_idle_tela()
    unloaded, released, skipped = container.manager.unload_all_idle_features(
        pending_by_feature=pending_map,
        running_by_feature=running_map,
        release_pinned=req.release_pinned,
    )
    msg = (
        f"已卸载 {len(unloaded)} 个空闲功能，释放 {len(released)} 个底层组件"
        if unloaded or released
        else "当前没有可释放的空闲模型"
    )
    if skipped:
        msg += f"（已安全跳过 {len(skipped)} 个有任务或加载中的功能）"
    if tela_released:
        msg = "已释放 Tela 引擎" + (f"，{msg}" if unloaded or released else "")
    return MaintenanceUnloadIdleResponse(
        unloaded_features=unloaded,
        released_components=released,
        skipped_features=skipped,
        message=msg + "。",
    )


@router.post(
    "/models/components/{component_id}/tier",
    response_model=ComponentTierResponse,
    operation_id="setComponentTier",
    summary="手动切换空闲组件的存储层级（VRAM / RAM / 异步换页）",
)
def set_component_tier(
    component_id: ComponentId,
    body: ComponentTierRequest,
    container: ContainerDep,
) -> ComponentTierResponse:
    """将已加载且未在运行中的组件在 VRAM、RAM（热待命）与 OFFLOAD_STREAM 间切换。"""
    try:
        entry = container.manager.set_component_tier(
            component_id,
            body.target_tier,
            busy_components=container.queue.busy_components(),
        )
        return ComponentTierResponse(
            component_id=entry.component_id,
            tier=entry.tier,
            quant_mode=entry.quant_mode,
            pinned=entry.pinned,
        )
    except (FeatureBusyError, BudgetExceededError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post(
    "/models/tela/unload",
    operation_id="releaseTela",
    summary="释放空闲 Tela 引擎",
    tags=["模型管理"],
)
def release_tela(container: ContainerDep) -> dict[str, bool]:
    with container.admission_lock:
        if container.queue.tela_active:
            raise HTTPException(409, "请等待 Tela 任务队列完成。")
        return {"released": container.queue.release_idle_tela()}
