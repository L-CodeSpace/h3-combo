from __future__ import annotations

from h3_combo.catalog import ComponentId, FeatureId


class SchedulerError(Exception):
    """调度器、准入控制与显存/内存资源管理的异常基类。"""


class BudgetExceededError(SchedulerError):
    """加载或提升模型超出显存或系统内存硬上限时抛出。"""

    def __init__(
        self,
        message: str,
        *,
        vram_required_gb: float,
        vram_limit_gb: float,
        ram_required_gb: float,
        ram_limit_gb: float,
        suggestions: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.vram_required_gb = vram_required_gb
        self.vram_limit_gb = vram_limit_gb
        self.ram_required_gb = ram_required_gb
        self.ram_limit_gb = ram_limit_gb
        self.suggestions = suggestions


class ModelNotLoadedError(SchedulerError):
    """向尚未载入内存（RAM）或显存（VRAM）的功能提交任务时抛出。"""

    def __init__(self, feature_id: FeatureId) -> None:
        self.feature_id = feature_id
        super().__init__(
            f"功能 '{feature_id.value}' 尚未载入内存或显存，禁止入队。"
            f"请先调用 POST /models/features/{feature_id.value}/load 加载模型。"
        )


class FeatureLoadingError(SchedulerError):
    """功能正处于后台下载或权重加载中（LOADING）、暂不可接收任务时抛出。"""

    def __init__(self, feature_id: FeatureId) -> None:
        self.feature_id = feature_id
        super().__init__(
            f"功能 '{feature_id.value}' 正在后台下载或载入权重中（LOADING），"
            "请等待加载完成后再提交任务（可通过 GET /system/activity 查看实时进度）。"
        )


class FeatureDrainingError(SchedulerError):
    """功能处于排空待卸载（DRAINING）状态、拒绝接收新请求时抛出。"""

    def __init__(self, feature_id: FeatureId, remaining_jobs: int) -> None:
        self.feature_id = feature_id
        self.remaining_jobs = remaining_jobs
        super().__init__(
            f"功能 '{feature_id.value}' 正在等待队列排空后卸载"
            f"（剩余 {remaining_jobs} 个任务），当前不接受新任务。"
        )


class FeatureBusyError(SchedulerError):
    """尝试手动迁移正在被运行中任务占用的组件时抛出。"""

    def __init__(self, component_id: ComponentId) -> None:
        self.component_id = component_id
        super().__init__(f"组件 '{component_id.value}' 正在执行推理任务，暂不允许切换存储层级。")


class JobNotFoundError(SchedulerError):
    """指定的任务 ID 不存在时抛出。"""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        super().__init__(f"未找到任务 '{job_id}'。")


class ArtifactNotFoundError(SchedulerError):
    """指定 job_id 下不存在对应产物文件时抛出。"""

    def __init__(self, job_id: str, filename: str) -> None:
        self.job_id = job_id
        self.filename = filename
        super().__init__(f"任务 '{job_id}' 下不存在产物文件 '{filename}'。")


class PrefetchBusyError(SchedulerError):
    """已有后台预下载任务在运行时尝试并发启动第二个预下载时抛出。"""

    def __init__(self, active_feature: FeatureId) -> None:
        self.active_feature = active_feature
        super().__init__(
            f"当前正在后台预下载 '{active_feature.value}'，请等待本次预下载完成后再下载其他模型。"
        )


class LoadCancelledError(SchedulerError):
    """后台加载中的模型被用户切换或主动中止时抛出。"""

    def __init__(self, feature_id: FeatureId) -> None:
        self.feature_id = feature_id
        super().__init__(f"模型 '{feature_id.value}' 的后台加载已中止并释放预留空间。")
