from __future__ import annotations

import hmac
import re
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, HTMLResponse
from sse_starlette.sse import EventSourceResponse

from h3_combo.catalog import FEATURES, ComponentId, FeatureId, StorageTier
from h3_combo.config import AppSettings, EngineMode, sample_live_memory
from h3_combo.pipelines import (
    PromptLlmError,
    extract_video_frame,
    plan_long_video_segments,
)
from h3_combo.prompts import PromptSceneContext
from h3_combo.scheduler import (
    ArtifactNotFoundError,
    BudgetExceededError,
    FeatureBusyError,
    FeatureDrainingError,
    FeatureLifecycleState,
    FeatureLoadingError,
    JobNotFoundError,
    JobStatus,
    ModelNotLoadedError,
    PrefetchBusyError,
    build_features_readiness,
    plan_smart_load,
)
from h3_combo.server.log_store import LogQueryResponse
from h3_combo.server.lora_presets import discover_lora_presets
from h3_combo.server.schemas import (
    AccelerationConfig,
    AccelerationStatusResponse,
    ArtifactToAssetRequest,
    AssetRecord,
    BudgetSnapshot,
    ComponentTierRequest,
    ComponentTierResponse,
    DryRunRequest,
    DryRunResult,
    FeatureLoadRequest,
    FeatureRuntimeInfo,
    FeaturesReadinessSnapshot,
    FeatureUnloadRequest,
    ImageEditRequest,
    ImageGenerateRequest,
    JobArtifactsResponse,
    JobListResponse,
    JobOwnerSummary,
    JobProgressSnapshot,
    LoraAdapterSpec,
    LoraPresetInfo,
    MaintenanceDemoteAllResponse,
    MaintenanceUnloadIdleResponse,
    MaintenanceUnloadRequest,
    PrefetchStatus,
    PromptEnhanceRequest,
    PromptEnhanceResponse,
    PromptLlmConfigPublic,
    PromptLlmConfigUpdateRequest,
    PromptLlmModelsRequest,
    PromptLlmModelsResponse,
    PromptLlmTestRequest,
    PromptLlmTestResponse,
    QualityContextRequest,
    ServerActivitySnapshot,
    SmartLoadExecuteResponse,
    SmartLoadPlan,
    SmartLoadRequest,
    SystemStatusResponse,
    UnloadResult,
    VideoEditRequest,
    VideoGenerateRequest,
    VideoUpscaleRequest,
)
from h3_combo.server.state import AppContainer, build_container, schedule_startup_preloads

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
REDOC_V3_JS_URL = "https://cdn.redoc.ly/redoc/v3.x/bundles/redoc.standalone.js"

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


def get_container(request: Request) -> AppContainer:
    """依赖注入函数：获取由 lifespan 托管的应用运行时容器。"""
    container: AppContainer = request.app.state.container
    return container


ContainerDep = Annotated[AppContainer, Depends(get_container)]

_VALID_USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class ClientIdentity:
    """从请求头解析出的客户端用户标识与管理员密钥校验结果。"""

    user_id: str | None
    is_admin: bool
    admin_secret_invalid: bool


def _normalize_user_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or not _VALID_USER_ID_RE.match(cleaned):
        return None
    return cleaned


def get_client_identity(
    container: ContainerDep,
    x_h3_user_id: Annotated[str | None, Header(alias="X-H3-User-Id")] = None,
    x_h3_admin_secret: Annotated[str | None, Header(alias="X-H3-Admin-Secret")] = None,
) -> ClientIdentity:
    """解析多用户 ID 与管理员密钥（使用恒定时间比对，留空配置时永不放行管理员视角）。"""
    user_id = _normalize_user_id(x_h3_user_id)
    configured_secret = container.settings.admin_secret.strip()
    provided_secret = (x_h3_admin_secret or "").strip()

    if configured_secret and provided_secret:
        if hmac.compare_digest(
            provided_secret.encode("utf-8"),
            configured_secret.encode("utf-8"),
        ):
            return ClientIdentity(
                user_id=user_id,
                is_admin=True,
                admin_secret_invalid=False,
            )
        return ClientIdentity(
            user_id=user_id,
            is_admin=False,
            admin_secret_invalid=True,
        )

    return ClientIdentity(
        user_id=user_id,
        is_admin=False,
        admin_secret_invalid=bool(provided_secret),
    )


ClientIdentityDep = Annotated[ClientIdentity, Depends(get_client_identity)]


def _resolve_assets_or_404(container: AppContainer, asset_ids: tuple[str, ...]) -> list[str]:
    paths: list[str] = []
    for aid in asset_ids:
        try:
            paths.append(str(container.assets.resolve_path(aid)))
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"未找到上传素材 '{aid}'，请先调用 POST /assets/upload 上传。",
            ) from exc
    return paths


def _resolve_image_feature_and_validate(
    body: ImageGenerateRequest | ImageEditRequest,
    *,
    is_edit: bool,
    ref_count: int,
) -> tuple[FeatureId, str]:
    """解析图像任务目标功能并校验各模型专属能力边界（RGBA / 坐标框 / 参考数）。"""
    allowed_image_features = (
        FeatureId.IMAGE_T2I,
        FeatureId.IMAGE_EDIT,
        FeatureId.IMAGE_QWEN_21,
        FeatureId.IMAGE_QWEN_21_TURBO,
        FeatureId.IMAGE_FLUX3_KLEIN,
    )
    if body.model_variant is not None:
        if body.model_variant not in allowed_image_features:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "model_variant 必须为有效的图像模型（image_t2i / image_edit / "
                    "image_qwen_21 / image_qwen_21_turbo / image_flux3_klein）。"
                ),
            )
        target_feature = body.model_variant
        if is_edit and target_feature == FeatureId.IMAGE_T2I:
            target_feature = FeatureId.IMAGE_EDIT
    else:
        target_feature = FeatureId.IMAGE_EDIT if is_edit else FeatureId.IMAGE_T2I

    is_qwen = target_feature in (FeatureId.IMAGE_QWEN_21, FeatureId.IMAGE_QWEN_21_TURBO)
    is_flux3 = target_feature == FeatureId.IMAGE_FLUX3_KLEIN

    if (body.transparent_background or body.qwen_layer_mode != "none") and not is_qwen:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="原生透明通道（RGBA）与图层抠图模式仅适用于 Qwen-Image 2.1 / 2.1 Turbo。",
        )

    if body.qwen_layer_mode == "extract_subject" and ref_count == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="主体一键抠图模式请先上传至少 1 张参考图片。",
        )

    if body.bounding_boxes and not is_flux3:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="0–1000 坐标框精准排版与局部编辑仅适用于 FLUX.3 Image Klein 模型。",
        )

    if (is_qwen or is_flux3) and ref_count > 10:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Qwen-Image 2.1 与 FLUX.3 Image Klein 最多支持同时传入 10 张参考图片。",
        )

    prompt_clean = body.prompt.strip()
    if not prompt_clean:
        if body.qwen_layer_mode == "extract_subject":
            prompt_clean = "提取图中的核心主体，完整去除背景并保留清晰透明边缘。"
        elif body.bounding_boxes:
            prompt_clean = "按指定坐标框布局精准编辑画面，框外其余区域保持原样不变。"
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="请填写画面或编辑描述提示词。",
            )

    if body.style_preset and body.style_preset.strip():
        prompt_clean = f"{prompt_clean}。画面风格：{body.style_preset.strip()}"

    return target_feature, prompt_clean


def _resolve_loras_or_404(
    container: AppContainer,
    loras: tuple[LoraAdapterSpec, ...],
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for spec in loras:
        repo_or_path = spec.repo_or_path.strip()
        weight_name = spec.weight_name
        if repo_or_path.startswith("asset:"):
            asset_id = repo_or_path[len("asset:") :].strip()
            try:
                local_path = container.assets.resolve_path(asset_id)
            except KeyError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"未找到上传的 LoRA 文件 '{asset_id}'，请重新上传。",
                ) from exc
            repo_or_path = str(local_path)
            if not weight_name:
                weight_name = local_path.name
        resolved.append(
            {
                "repo_or_path": repo_or_path,
                "weight_name": weight_name,
                "scale": spec.scale,
            }
        )
    return resolved


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """构建 MiniMax H3 全家桶加速套件的 FastAPI OpenAPI 服务。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = build_container(settings)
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
        version="0.1.28",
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

    @app.get("/", include_in_schema=False)
    def web_console() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/redoc", include_in_schema=False)
    def redoc_v3_docs() -> HTMLResponse:
        """提供 ReDoc v3（ES Module）交互式 OpenAPI 文档页面。"""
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

    # ------------------------------------------------------------------
    # 系统状态与实时遥测
    # ------------------------------------------------------------------
    @app.get(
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

    @app.get(
        "/system/activity",
        response_model=ServerActivitySnapshot,
        operation_id="getServerActivity",
        summary="查询服务器实时活动状态（下载/载入/推理步数与时间线）",
        tags=["系统状态"],
    )
    def get_server_activity(container: ContainerDep) -> ServerActivitySnapshot:
        """类 WanGP 顶栏的实时播报接口：展示下载分片/网速、权重载入、推理步数与活动日志。"""
        return container.activity.snapshot()

    @app.get(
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

    @app.get(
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

    @app.get(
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

    # ------------------------------------------------------------------
    # 模型池、资源预算与排空式卸载
    # ------------------------------------------------------------------
    @app.get(
        "/models/budget",
        response_model=BudgetSnapshot,
        operation_id="getModelsBudget",
        summary="查看显存/内存负载预算与模型状态池",
        tags=["模型与资源预算"],
    )
    def get_models_budget(container: ContainerDep) -> BudgetSnapshot:
        """返回双进度条资源预算快照、共享底座节省量、组件引用计数以及全部功能的生命周期状态。"""
        return container.queue.get_budget_snapshot()

    @app.get(
        "/models/readiness",
        response_model=FeaturesReadinessSnapshot,
        operation_id="getModelsReadiness",
        summary="查询面向普通用户的人话模型就绪清单与下载后预计载入耗时",
        tags=["模型与资源预算"],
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

    @app.get(
        "/models/prefetch/status",
        response_model=PrefetchStatus,
        operation_id="getPrefetchStatus",
        summary="查询独立后台预下载通道的实时进度",
        tags=["模型与资源预算"],
    )
    def get_prefetch_status(container: ContainerDep) -> PrefetchStatus:
        """查看当前单任务后台预下载通道的进度、网速与已下载体积。"""
        return container.prefetcher.get_status()

    def _ensure_cuda_feature_supported(container: AppContainer, feature_id: FeatureId) -> None:
        """在真实 CUDA 模式下拦截上游尚未支持的功能，避免白下权重或必挂。"""
        spec = FEATURES[feature_id]
        if container.hardware.effective_engine == EngineMode.CUDA and not spec.cuda_supported:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=spec.unsupported_reason or f"功能 '{spec.display_name}' 暂未支持。",
            )

    @app.post(
        "/models/features/{feature_id}/prefetch",
        response_model=PrefetchStatus,
        operation_id="prefetchFeatureWeights",
        summary="提前后台下载指定功能的模型权重到磁盘缓存（0 显存，与生成不冲突）",
        tags=["模型与资源预算"],
    )
    def prefetch_feature_weights(
        feature_id: FeatureId,
        response: Response,
        container: ContainerDep,
    ) -> PrefetchStatus:
        """单任务后台预下载权重到本地缓存目录，不占用显存/内存、不打断正在生成的任务。"""
        _ensure_cuda_feature_supported(container, feature_id)
        budget_snap = container.queue.get_budget_snapshot()
        loaded_cids = {c.component_id for c in budget_snap.budget.components}
        try:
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

    @app.put(
        "/models/budget/quality",
        response_model=BudgetSnapshot,
        operation_id="updateQualityContext",
        summary="切换预算画质与视频时长档位",
        tags=["模型与资源预算"],
    )
    def update_quality_context(
        body: QualityContextRequest,
        container: ContainerDep,
    ) -> BudgetSnapshot:
        """联动调整分辨率与视频时长档位，实时重算运行时峰值激活显存预算。"""
        container.manager.set_quality_context(body.quality_preset, body.video_duration_sec)
        return container.queue.get_budget_snapshot()

    @app.post(
        "/models/budget/dry-run",
        response_model=DryRunResult,
        operation_id="dryRunModelLoad",
        summary="预计算（Dry-Run）加载某功能的资源增量",
        tags=["模型与资源预算"],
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

    @app.post(
        "/models/smart-load/plan",
        response_model=SmartLoadPlan,
        operation_id="planSmartModelLoad",
        summary="智能载入预演规划（LRU 级联腾挪，供前端模态框展示）",
        tags=["模型与资源预算"],
    )
    def plan_smart_model_load(
        body: SmartLoadRequest,
        container: ContainerDep,
    ) -> SmartLoadPlan:
        """按上次使用时间（LRU）生成智能腾挪方案：

        两个小功能可共存时返回 can_coexist=true 且无需弹窗；需要降级旧模型到内存
        或卸载到硬盘（或单卡显存装不下自动改用异步换页）时返回完整变动清单供模态框确认。
        """
        _ensure_cuda_feature_supported(container, body.feature_id)
        pending_map, running_map = container.queue.get_feature_job_counts()
        return plan_smart_load(
            container.manager,
            body.feature_id,
            pending_by_feature=pending_map,
            running_by_feature=running_map,
            quality_preset=body.quality_preset,
            video_duration_sec=body.video_duration_sec,
        )

    @app.post(
        "/models/smart-load/execute",
        response_model=SmartLoadExecuteResponse,
        operation_id="executeSmartModelLoad",
        summary="确认执行智能载入与 LRU 自动降级/卸载",
        tags=["模型与资源预算"],
    )
    def execute_smart_model_load(
        body: SmartLoadRequest,
        response: Response,
        container: ContainerDep,
    ) -> SmartLoadExecuteResponse:
        """执行智能载入方案：自动将最久未用旧模型降级至 RAM 或卸载至硬盘，

        若目标旧模型有排队任务则先置为 DRAINING 等待跑完后再自动接续载入新功能。
        """
        _ensure_cuda_feature_supported(container, body.feature_id)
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

    @app.post(
        "/models/features/{feature_id}/load",
        response_model=FeatureRuntimeInfo,
        operation_id="loadFeature",
        summary="异步加载指定 H3 功能到显存或内存",
        tags=["模型与资源预算"],
    )
    def load_feature(
        feature_id: FeatureId,
        response: Response,
        container: ContainerDep,
        body: FeatureLoadRequest | None = None,
    ) -> FeatureRuntimeInfo:
        """校验硬上限预算后推入后台串行加载队列（202 Accepted，状态为 LOADING）；

        若模型已处于目标层级则直接返回 200 OK；预算超限或正在排空返回 409。
        """
        _ensure_cuda_feature_supported(container, feature_id)
        req = body or FeatureLoadRequest()
        try:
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

    @app.post(
        "/models/features/{feature_id}/unload",
        response_model=UnloadResult,
        operation_id="unloadFeature",
        summary="安全卸载功能（存在队列时自动排空后再卸载）",
        tags=["模型与资源预算"],
    )
    def unload_feature(
        feature_id: FeatureId,
        response: Response,
        container: ContainerDep,
        body: FeatureUnloadRequest | None = None,
    ) -> UnloadResult:
        """空闲时立即释放（200）；存在排队或运行任务时置为 DRAINING 拦截新任务，

        待存量队列全部跑完后自动卸载释放（202）。
        """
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

    @app.post(
        "/models/maintenance/demote-all-vram",
        response_model=MaintenanceDemoteAllResponse,
        operation_id="demoteAllIdleVramToRam",
        summary="手动兜底：一键将所有空闲显存模型降级到内存热待命",
        tags=["模型与资源预算"],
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

    @app.post(
        "/models/maintenance/unload-idle",
        response_model=MaintenanceUnloadIdleResponse,
        operation_id="unloadAllIdleFeatures",
        summary="手动兜底：一键卸载全部空闲模型到硬盘释放显存与内存",
        tags=["模型与资源预算"],
    )
    def unload_all_idle_features(
        container: ContainerDep,
        body: MaintenanceUnloadRequest | None = None,
    ) -> MaintenanceUnloadIdleResponse:
        """一键释放所有无排队/运行任务的空闲功能到硬盘。

        默认保留共享底座，可传 ``release_pinned=true`` 深度清空。
        """
        req = body or MaintenanceUnloadRequest()
        pending_map, running_map = container.queue.get_feature_job_counts()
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
        return MaintenanceUnloadIdleResponse(
            unloaded_features=unloaded,
            released_components=released,
            skipped_features=skipped,
            message=msg + "。",
        )

    @app.post(
        "/models/components/{component_id}/tier",
        response_model=ComponentTierResponse,
        operation_id="setComponentTier",
        summary="手动切换空闲组件的存储层级（VRAM / RAM / 异步换页）",
        tags=["模型与资源预算"],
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

    # ------------------------------------------------------------------
    # CUDA 加速配置
    # ------------------------------------------------------------------
    @app.get(
        "/acceleration",
        response_model=AccelerationStatusResponse,
        operation_id="getAccelerationConfig",
        summary="查询当前 CUDA 加速配置与实际生效方案",
        tags=["CUDA 加速配置"],
    )
    def get_acceleration_config(container: ContainerDep) -> AccelerationStatusResponse:
        """查看当前加速开关及经硬件探测与安全护栏处理后的实际生效方案。"""
        svc = container.pipeline_service
        return AccelerationStatusResponse(
            config=svc.get_acceleration_config(),
            resolved_flash_vram=svc.resolve_plan_for_feature(
                FeatureId.VIDEO_FLASH_FL2VA, StorageTier.VRAM
            ),
            resolved_pro_vram=svc.resolve_plan_for_feature(
                FeatureId.VIDEO_PRO_FL2VA, StorageTier.VRAM
            ),
            resolved_pro_offload=svc.resolve_plan_for_feature(
                FeatureId.VIDEO_PRO_FL2VA, StorageTier.OFFLOAD_STREAM
            ),
        )

    @app.put(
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
            resolved_pro_vram=svc.resolve_plan_for_feature(
                FeatureId.VIDEO_PRO_FL2VA, StorageTier.VRAM
            ),
            resolved_pro_offload=svc.resolve_plan_for_feature(
                FeatureId.VIDEO_PRO_FL2VA, StorageTier.OFFLOAD_STREAM
            ),
        )

    # ------------------------------------------------------------------
    # 输入参考素材上传
    # ------------------------------------------------------------------
    @app.post(
        "/assets/upload",
        response_model=AssetRecord,
        status_code=status.HTTP_201_CREATED,
        operation_id="uploadReferenceAsset",
        summary="上传参考图片/视频/音频素材",
        tags=["素材上传"],
    )
    def upload_reference_asset(
        container: ContainerDep,
        file: Annotated[UploadFile, File(description="待上传的参考图片、视频或音频文件。")],
    ) -> AssetRecord:
        """上传参考素材并返回独立 asset_id，供图生视频、首尾帧、多图或 Ref2VA 编辑引用。"""
        data = file.file.read()
        if not data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="上传文件内容为空。",
            )
        return container.assets.save_bytes(
            filename=file.filename or "upload.bin",
            content_type=file.content_type or "application/octet-stream",
            data=data,
        )

    @app.post(
        "/assets/upload-lora",
        response_model=AssetRecord,
        status_code=status.HTTP_201_CREATED,
        operation_id="uploadLoraWeights",
        summary="上传自定义 LoRA 权重文件（.safetensors）",
        tags=["素材上传"],
    )
    def upload_lora_weights(
        container: ContainerDep,
        file: Annotated[UploadFile, File(description="待上传的 .safetensors LoRA 权重文件。")],
    ) -> AssetRecord:
        """上传用户自定义 LoRA 权重文件，返回 asset_id（提交任务时以 asset:<id> 引用）。"""
        fname = file.filename or ""
        if not fname.lower().endswith(".safetensors"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="仅支持上传 .safetensors 格式的 LoRA 权重文件。",
            )
        data = file.file.read()
        if not data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="上传的 LoRA 文件内容为空。",
            )
        return container.assets.save_bytes(
            filename=fname,
            content_type="application/octet-stream",
            data=data,
        )

    @app.get(
        "/loras/presets",
        response_model=list[LoraPresetInfo],
        operation_id="listLoraPresets",
        summary="获取内置精选及本地目录（H3_LORA_DIR）LoRA 插件清单",
        tags=["任务提交"],
    )
    def list_lora_presets(container: ContainerDep) -> list[LoraPresetInfo]:
        """返回面向视频/图片创作者精选的官方、社区及本地扫描到的 LoRA 插件列表。"""
        return discover_lora_presets(container.settings.lora_dir)

    @app.post(
        "/assets/from-artifact",
        response_model=AssetRecord,
        status_code=status.HTTP_201_CREATED,
        operation_id="createAssetFromArtifact",
        summary="零上传将已有任务产物转为参考素材（支持视频首/尾帧抽取）",
        tags=["素材上传"],
    )
    def create_asset_from_artifact(
        body: ArtifactToAssetRequest,
        container: ContainerDep,
    ) -> AssetRecord:
        """无需重新上传，直接复用服务端已有任务产物或抽取视频尾帧用于续写。"""
        try:
            src_path, content_type = container.queue.resolve_artifact_path(
                body.job_id,
                body.filename,
            )
        except (JobNotFoundError, ArtifactNotFoundError) as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

        if body.extract_frame != "none":
            thumb_fallback = src_path.parent / "thumb.webp"
            with tempfile.TemporaryDirectory() as tmp_dir:
                frame_name = f"{body.job_id[:8]}_{body.extract_frame}_frame.png"
                out_frame = Path(tmp_dir) / frame_name
                extract_video_frame(
                    src_path,
                    out_frame,
                    position=body.extract_frame,
                    fallback_image_path=thumb_fallback if thumb_fallback.is_file() else None,
                )
                return container.assets.save_file_copy(
                    out_frame,
                    filename=frame_name,
                    content_type="image/png",
                )

        return container.assets.save_file_copy(
            src_path,
            filename=f"{body.job_id[:8]}_{src_path.name}",
            content_type=content_type,
        )

    @app.get(
        "/prompts/llm-config",
        response_model=PromptLlmConfigPublic,
        operation_id="getPromptLlmConfig",
        summary="查询全局共享的外接提示词润色模型配置（脱敏）",
        tags=["任务提交"],
    )
    def get_prompt_llm_config(container: ContainerDep) -> PromptLlmConfigPublic:
        """返回后端持久化保存的全局外接润色模型状态（API Key 仅返回脱敏掩码）。"""
        return container.prompt_llm.get_public_config()

    @app.put(
        "/prompts/llm-config",
        response_model=PromptLlmConfigPublic,
        operation_id="updatePromptLlmConfig",
        summary="保存全局共享的外接提示词润色模型配置",
        tags=["任务提交"],
    )
    def update_prompt_llm_config(
        body: PromptLlmConfigUpdateRequest,
        container: ContainerDep,
    ) -> PromptLlmConfigPublic:
        """将 URL、API Key 与模型名称保存到后端文件，所有用户全局共用。"""
        try:
            return container.prompt_llm.update_config(
                enabled=body.enabled,
                base_url=body.base_url,
                model=body.model,
                api_key=body.api_key,
                clear_api_key=body.clear_api_key,
                follow_input_language=body.follow_input_language,
                timeout_s=body.timeout_s,
            )
        except PromptLlmError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.post(
        "/prompts/llm-config/models",
        response_model=PromptLlmModelsResponse,
        operation_id="listPromptLlmModels",
        summary="拉取外接模型服务的可用模型列表",
        tags=["任务提交"],
    )
    def list_prompt_llm_models(
        container: ContainerDep,
        body: PromptLlmModelsRequest | None = None,
    ) -> PromptLlmModelsResponse:
        """代理请求 OpenAI 兼容 `/models` 接口，辅助用户选择外接模型名称。"""
        req = body or PromptLlmModelsRequest()
        try:
            models = container.prompt_llm.list_remote_models(
                base_url=req.base_url,
                api_key=req.api_key,
            )
            return PromptLlmModelsResponse(models=tuple(models))
        except PromptLlmError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.post(
        "/prompts/llm-config/test",
        response_model=PromptLlmTestResponse,
        operation_id="testPromptLlmConfig",
        summary="测试外接提示词润色模型连通性",
        tags=["任务提交"],
    )
    def test_prompt_llm_config(
        container: ContainerDep,
        body: PromptLlmTestRequest | None = None,
    ) -> PromptLlmTestResponse:
        """发送轻量测试请求验证 URL、API Key 与模型可用性。"""
        req = body or PromptLlmTestRequest()
        try:
            ok, model_name, latency_ms, message = container.prompt_llm.test_connection(
                base_url=req.base_url,
                api_key=req.api_key,
                model=req.model,
            )
            return PromptLlmTestResponse(
                ok=ok,
                model=model_name,
                latency_ms=latency_ms,
                message=message,
            )
        except PromptLlmError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.post(
        "/prompts/enhance",
        response_model=PromptEnhanceResponse,
        operation_id="enhancePrompt",
        summary="提示词一键润色扩写（优先外接模型，未配置时回退内置规则）",
        tags=["任务提交"],
    )
    def enhance_prompt(
        body: PromptEnhanceRequest,
        container: ContainerDep,
    ) -> PromptEnhanceResponse:
        """按所选模型、参数与视觉素材动态装配官方 H3 Skill，单次会话返回正/负面提示词。"""
        scene_ctx = PromptSceneContext(
            mode=body.mode,
            feature_id=body.feature_id,
            width=body.width,
            height=body.height,
            duration_sec=body.duration_sec,
            generate_audio=body.generate_audio,
            has_first_frame=body.has_first_frame,
            has_last_frame=body.has_last_frame,
            has_mask=body.has_mask,
            ref_image_count=body.ref_image_count,
            ref_video_count=body.ref_video_count,
            ref_audio_count=body.ref_audio_count,
            existing_negative_prompt=body.existing_negative_prompt,
            visual_labels=tuple(item.label for item in body.visual_inputs),
        )
        visual_pairs = tuple((item.label, item.data_url) for item in body.visual_inputs)
        try:
            res = container.prompt_llm.enhance(
                body.prompt,
                mode=body.mode,
                language=body.language,
                scene_context=scene_ctx,
                visual_inputs=visual_pairs,
            )
        except PromptLlmError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        return PromptEnhanceResponse(
            original_prompt=body.prompt,
            enhanced_prompt=res.enhanced_prompt,
            negative_prompt=res.negative_prompt,
            used_model=res.used_model,
            model_name=res.model_name,
            scene_id=res.scene_id,
            scene_label=res.scene_label,
            skills_used=res.skills_used,
            note=res.note,
        )

    # ------------------------------------------------------------------
    # 任务提交（准入受控 + 显存优先队列）
    # ------------------------------------------------------------------
    def _build_image_job_payload(
        container: AppContainer,
        body: ImageGenerateRequest | ImageEditRequest,
        *,
        target_feature: FeatureId,
        prompt_clean: str,
        ref_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        spec = FEATURES[target_feature]
        mask_img_path = (
            _resolve_assets_or_404(container, (body.mask_image_asset_id,))[0]
            if body.mask_image_asset_id
            else None
        )
        resolved_loras = _resolve_loras_or_404(container, body.loras)
        effective_transparent = body.transparent_background or body.qwen_layer_mode in (
            "rgba_generate",
            "extract_subject",
        )
        payload: dict[str, Any] = {
            "prompt": prompt_clean,
            "negative_prompt": body.negative_prompt,
            "transparent_background": effective_transparent,
            "qwen_layer_mode": body.qwen_layer_mode,
            "poster_text": body.poster_text.strip(),
            "bounding_boxes": [b.model_dump() for b in body.bounding_boxes],
            "style_preset": body.style_preset,
            "mask_image_path": mask_img_path,
            "loras": resolved_loras,
            "width": body.width,
            "height": body.height,
            "steps": body.steps if body.steps is not None else spec.default_steps,
            "guidance_scale": (
                body.guidance_scale
                if body.guidance_scale is not None
                else spec.default_guidance_scale
            ),
            "seed": body.seed,
        }
        if ref_paths:
            payload["reference_image_paths"] = ref_paths
        return payload

    @app.post(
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
        target_feature, prompt_clean = _resolve_image_feature_and_validate(
            body, is_edit=False, ref_count=0
        )
        payload = _build_image_job_payload(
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

    @app.post(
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
        ref_paths = _resolve_assets_or_404(container, body.reference_asset_ids)
        target_feature, prompt_clean = _resolve_image_feature_and_validate(
            body, is_edit=True, ref_count=len(ref_paths)
        )
        payload = _build_image_job_payload(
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

    @app.post(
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
                    "Wan 2.2 I2V A14B 图生视频必须提供首帧图片"
                    "（纯文字生成请切换至 Wan 2.2 T2V A14B）。"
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
            _resolve_assets_or_404(container, (body.first_frame_asset_id,))[0]
            if body.first_frame_asset_id
            else None
        )
        last_path = (
            _resolve_assets_or_404(container, (body.last_frame_asset_id,))[0]
            if body.last_frame_asset_id
            else None
        )
        resolved_loras = _resolve_loras_or_404(container, body.loras)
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
        default_steps = 4 if use_wan_lightning else spec.default_steps
        default_cfg = 1.0 if use_wan_lightning else spec.default_guidance_scale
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
                    "steps": body.steps if body.steps is not None else default_steps,
                    "guidance_scale": (
                        1.0
                        if use_wan_lightning
                        else (
                            body.guidance_scale if body.guidance_scale is not None else default_cfg
                        )
                    ),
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

    @app.post(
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
                prompt_clean = (
                    f"{prompt_clean}。保持人物唇形与参考人声精准同步，自然微表情与眼神交流。"
                )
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
        img_paths = _resolve_assets_or_404(container, body.reference_image_asset_ids)
        vid_paths = _resolve_assets_or_404(container, body.reference_video_asset_ids)
        aud_paths = _resolve_assets_or_404(container, body.reference_audio_asset_ids)
        resolved_loras = _resolve_loras_or_404(container, body.loras)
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
                    "generate_audio": body.generate_audio,
                    "seed": body.seed,
                },
                quality_preset=body.quality_preset,
                video_duration_sec=body.duration_sec,
                owner_id=identity.user_id,
            )
        except (ModelNotLoadedError, FeatureLoadingError, FeatureDrainingError) as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.post(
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

    # ------------------------------------------------------------------
    # 任务列表（按用户隔离 / 管理员全员视角）、进度监控与按 job_id 隔离获取产物
    # ------------------------------------------------------------------
    @app.get(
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

    @app.get(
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

    @app.get(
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

    @app.post(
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

    @app.get(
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

    @app.get(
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

    return app
