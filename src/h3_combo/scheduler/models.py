"""调度器公开 DTO、枚举与驻留模型摘要构造。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe
from h3_combo.catalog import FeatureId


class JobStatus(StrEnum):
    """排队任务的生命周期状态。"""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobStage(StrEnum):
    """进度遥测中上报的细粒度流水线阶段。"""

    QUEUED = "queued"
    TELA = "tela"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ArtifactMeta(BaseModel):
    """严格归属于单个 job_id 的单个输出文件元信息。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    filename: str = Field(description="产物文件名（如 output.png 或 output.mp4）。")
    content_type: str = Field(description="MIME 媒体类型。")
    size_bytes: int = Field(description="文件字节大小。")
    sha256: str = Field(description="文件 SHA-256 校验摘要。")
    download_url: str = Field(description="按 job_id 隔离的下载路径。")
    generated_at: float | None = Field(
        default=None,
        description="产物生成开始时间的 Unix 秒级时间戳（任务 started_at，缺失回退 created_at）。",
    )


ReferenceRole = Literal[
    "first_frame",
    "last_frame",
    "image",
    "video",
    "audio",
    "canvas",
    "mask",
    "extend_video",
    "dub_video",
]


class ReferenceInputMeta(BaseModel):
    """任务生成时所参考的输入素材元信息（归档在 outputs/<job_id>/refs/ 下）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: ReferenceRole = Field(
        description="参考角色：first_frame / last_frame / image / video / audio。"
    )
    label: str = Field(description="展示标签，如 首帧、尾帧、<Picture 1>、<Video 1>、<Audio 1>。")
    filename: str = Field(description="归档文件名（位于 outputs/<job_id>/refs/ 下）。")
    original_filename: str = Field(default="", description="原始上传文件名。")
    content_type: str = Field(description="MIME 媒体类型。")
    size_bytes: int = Field(description="文件字节大小。")
    download_url: str = Field(
        description="按 job_id 隔离的参考素材读取路径 /jobs/{job_id}/references/{filename}。"
    )
    thumbnail_url: str | None = Field(
        default=None, description="可选轻量封面路径（用于参考视频缩略图）。"
    )


class JobProgressSnapshot(BaseModel):
    """单个 job_id 的不可变实时进度、队列顺位与产物快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(description="全局唯一任务 ID（UUID）。")
    owner_id: str | None = Field(default=None, description="提交该任务的用户标识。")
    feature_id: FeatureId = Field(description="该任务调用的 Tela 功能 ID。")
    prompt_preview: str = Field(default="", description="任务提示词摘要（最多 500 字）。")
    params_summary: dict[str, Any] = Field(
        default_factory=dict,
        description="任务关键参数摘要（宽、高、时长、步数、Seed、配方等），便于跨刷新回显与复用。",
    )
    metrics: dict[str, Any] = Field(default_factory=dict, description="Tela 实测指标。")
    status: JobStatus = Field(description="任务状态（queued/running/completed/failed/cancelled）。")
    stage: JobStage = Field(description="当前执行阶段（queued/tela/done/failed/cancelled）。")
    step: int = Field(description="已完成去噪步数。")
    total_steps: int = Field(description="总去噪步数。")
    progress: float = Field(description="进度百分比（0.0 ~ 1.0）。")
    message: str = Field(description="当前阶段状态描述。")
    queue_position: int | None = Field(description="排队中的实际执行顺位（运行或完成后为 null）。")
    created_at: datetime = Field(description="入队时间（UTC）。")
    started_at: datetime | None = Field(description="开始执行时间（UTC）。")
    started_at_ts: float | None = Field(
        default=None,
        description="任务开始生成的 Unix 秒级时间戳（未开始时回退 created_at）。",
    )
    finished_at: datetime | None = Field(description="结束时间（UTC）。")
    step_duration_s: float | None = Field(default=None, description="平均每步耗时（秒/步）。")
    eta_seconds: float | None = Field(default=None, description="预计剩余完成时间（秒）。")
    queue_wait_seconds: float | None = Field(
        default=None,
        description="排队中距离开始执行的预计等待秒数（含前序任务与模型切换载入）。",
    )
    estimated_load_seconds: float | None = Field(
        default=None,
        description="本任务预计的模型切换/权重载入秒数（0 表示免重载热复用）。",
    )
    missing_weights_gib: float | None = Field(
        default=None,
        description="所需权重尚未缓存到本地时的缺失体积（GiB，不含首次下载网速耗时）。",
    )
    thumbnail_url: str | None = Field(
        default=None, description="轻量缩略图下载路径（如视频封面 thumb.webp）。"
    )
    preview_data_url: str | None = Field(
        default=None,
        description=(
            "去噪进行中的实时低清预览图（data:image/webp;base64,...，≤320px）。"
            "仅在 status=running 实时推送，任务结束后自动清空，不落盘。"
        ),
    )
    artifacts: tuple[ArtifactMeta, ...] = Field(description="该任务生成的产物清单。")
    references: tuple[ReferenceInputMeta, ...] = Field(
        default=(),
        description="该任务生成时所参考的输入素材清单（首尾帧、参考图、参考视频、参考音频）。",
    )
    error: str | None = Field(description="失败时的错误详情（成功时为 null）。")


class ResidentModelInfo(BaseModel):
    """当前驻留于显存（或热停泊于主机内存）的 Tela 模型信息，供顶部栏展示与一键切换使用。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tab: Literal["tela", "image_tela"] = Field(description="对应工作台主标签页。")
    model_id: str = Field(description="底层模型标识（如 ideogram-4.6 / tela-image / tela-int8）。")
    short_label: str = Field(description="顶部状态栏展示的精简模型名。")
    detail_label: str = Field(description="完整配方说明（用于悬停提示）。")
    video_mode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"] | None = Field(
        default=None, description="视频模型对应的创作模式。"
    )
    recipe: dict[str, Any] = Field(
        default_factory=dict, description="完整配方字典，点击后直接回填实现零重载复用。"
    )


def build_resident_model_info(
    recipe: VideoRecipe | ImageRecipe,
    video_mode: str | None = None,
) -> ResidentModelInfo:
    """将当前驻留配方归一化为顶部状态栏展示与一键回填所需的模型元信息。"""
    if isinstance(recipe, ImageRecipe):
        if recipe.model == "ideogram-4.6":
            short = "Ideogram 4.6"
        elif recipe.model == "qwen-image-2.1-turbo":
            short = "Qwen-Image 2.1"
        elif recipe.model == "krea-2-turbo":
            short = "Krea-2-Turbo"
        else:
            short = "FLUX 3 Klein"
        return ResidentModelInfo(
            tab="image_tela",
            model_id=recipe.model,
            short_label=short,
            detail_label=recipe.label,
            video_mode=None,
            recipe=recipe.model_dump(),
        )

    eff_mode: Literal["t2v", "fl2va", "ref2va", "remake", "extend", "dub"]
    if recipe.model == "wan2.2-t2v-a14b":
        eff_mode = "t2v"
        short = "Wan 2.2 T2V"
    elif recipe.model == "wan2.2-i2v-a14b":
        eff_mode = "fl2va"
        short = "Wan 2.2 I2V"
    elif recipe.model in ("tela-viggle-swap-w4a8", "tela-viggle-edit-w4a8"):
        eff_mode = "remake"
        short = "Viggle 换人" if recipe.model == "tela-viggle-swap-w4a8" else "Viggle 编辑"
    elif recipe.model in (
        "tela-ref2va-int8",
        "tela-ref2va-w4a8",
        "tela-ref2va-singularity-v3",
    ):
        eff_mode = "ref2va"
        if recipe.model == "tela-ref2va-singularity-v3":
            short = "Singularity V3 · 未蒸馏" if recipe.sampler == "base25" else "Singularity V3"
        else:
            prefix = "Ref2VA INT4" if recipe.model == "tela-ref2va-w4a8" else "Ref2VA"
            if recipe.sampler == "base25":
                short = f"{prefix} · 未蒸馏 25步"
            elif recipe.sampler == "pika6":
                short = f"{prefix} · Pika Flex"
            else:
                short = f"{prefix} · AnyFlow"
    else:
        if video_mode == "fl2va":
            eff_mode = "fl2va"
        elif video_mode == "extend":
            eff_mode = "extend"
        elif video_mode == "dub":
            eff_mode = "dub"
        else:
            eff_mode = "t2v"
        if recipe.sampler == "base25":
            short = "H3 INT4 未蒸馏 25步" if recipe.model == "tela-w4a8" else "H3 未蒸馏 25步"
        elif recipe.model == "tela-w4a8":
            short = "AnyFlow INT4"
        elif recipe.decoder == "dwd":
            short = f"π-H3 1.5 DWD {recipe.steps}步"
        elif recipe.sampler in ("piflow2", "piflow4"):
            short = f"π-H3 1.5 {recipe.steps}步"
        else:
            short = f"AnyFlow {recipe.steps}步"
    return ResidentModelInfo(
        tab="tela",
        model_id=recipe.model,
        short_label=short,
        detail_label=recipe.label,
        video_mode=eff_mode,
        recipe=recipe.model_dump(),
    )


class QueueSummary(BaseModel):
    """匿名队列深度统计，绝不暴露其他用户的 job_id 或产物信息。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tela_resident: bool = False
    tela_parked: bool = False
    tela_idle_s: int = 0
    tela_idle_remaining_s: float | None = None
    resident_model: ResidentModelInfo | None = None
    total_queued: int = Field(description="当前总排队任务数。")
    running_feature: FeatureId | None = Field(description="当前正在 GPU 上运行的功能 ID。")
    queued_by_feature: dict[FeatureId, int] = Field(description="按功能统计的排队任务数。")
    estimated_queue_remaining_seconds: float | None = Field(
        default=None,
        description="当前运行任务与全部排队任务的预计总剩余完成秒数（空闲时为 null）。",
    )


ProgressReporter = Callable[[JobStage, int, int, str], None]
