from __future__ import annotations

import shutil
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.acceleration import (
    AccelerationConfig,
    H3TextEncoderMode,
    ResolvedAccelerationPlan,
    resolve_acceleration_plan,
)
from h3_combo.acceleration.quantization import resolve_load_quant
from h3_combo.catalog import COMPONENTS, FEATURES, FeatureId, StorageTier
from h3_combo.config import AppSettings, EngineMode, HardwareProfile
from h3_combo.pipelines.cuda_engine import H3CudaEngine
from h3_combo.pipelines.mock_engine import H3MockEngine
from h3_combo.scheduler.activity import ServerActivityTracker
from h3_combo.scheduler.manager import ModelManager
from h3_combo.scheduler.queue import JobContext, ProgressReporter


class AssetRecord(BaseModel):
    """已上传参考素材（图片、视频或音频）的元信息记录。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str = Field(description="全局唯一素材 ID。")
    filename: str = Field(description="原始文件名。")
    content_type: str = Field(description="MIME 媒体类型。")
    size_bytes: int = Field(description="文件字节大小。")
    uploaded_at: datetime = Field(description="上传时间（UTC）。")


class AssetStore:
    """线程安全的本地上传素材存储，按独立 UUID asset_id 目录隔离。"""

    def __init__(self, upload_root: Path) -> None:
        self._root = upload_root
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._records: dict[str, tuple[AssetRecord, Path]] = {}

    def save_bytes(self, filename: str, content_type: str, data: bytes) -> AssetRecord:
        safe_name = Path(filename).name or "upload.bin"
        asset_id = uuid.uuid4().hex
        asset_dir = self._root / asset_id
        asset_dir.mkdir(parents=True, exist_ok=True)
        target_path = asset_dir / safe_name
        target_path.write_bytes(data)

        record = AssetRecord(
            asset_id=asset_id,
            filename=safe_name,
            content_type=content_type or "application/octet-stream",
            size_bytes=len(data),
            uploaded_at=datetime.now(UTC),
        )
        with self._lock:
            self._records[asset_id] = (record, target_path)
        return record

    def save_file_copy(
        self,
        source_path: Path,
        *,
        filename: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> AssetRecord:
        """将服务端已有产物文件复制登记为独立 asset_id，实现零上传跨功能复用。"""
        safe_name = Path(filename or source_path.name).name or "artifact.bin"
        asset_id = uuid.uuid4().hex
        asset_dir = self._root / asset_id
        asset_dir.mkdir(parents=True, exist_ok=True)
        target_path = asset_dir / safe_name
        shutil.copy2(source_path, target_path)

        record = AssetRecord(
            asset_id=asset_id,
            filename=safe_name,
            content_type=content_type or "application/octet-stream",
            size_bytes=target_path.stat().st_size,
            uploaded_at=datetime.now(UTC),
        )
        with self._lock:
            self._records[asset_id] = (record, target_path)
        return record

    def resolve_path(self, asset_id: str) -> Path:
        with self._lock:
            item = self._records.get(asset_id)
            if item is None or not item[1].is_file():
                msg = f"未找到上传素材 '{asset_id}'。"
                raise KeyError(msg)
            return item[1]


class H3PipelineService:
    """统一推理调度门面：持有当前 CUDA 加速配置并分发到真卡或 Mock 引擎。"""

    def __init__(
        self,
        hardware: HardwareProfile,
        settings: AppSettings,
        activity: ServerActivityTracker | None = None,
    ) -> None:
        self.hardware = hardware
        self.settings = settings
        self._lock = threading.RLock()
        self._accel_config = AccelerationConfig()
        self.cuda_engine = H3CudaEngine(hardware, settings, activity=activity)
        self.mock_engine = H3MockEngine(hardware, settings, activity=activity)

    def attach_manager(self, manager: ModelManager) -> None:
        self.cuda_engine.attach_manager(manager)
        self._manager = manager
        self._configure_loading(self._accel_config)

    def _configure_loading(self, config: AccelerationConfig) -> None:
        if not hasattr(self, "_manager"):
            return
        mode = self.cuda_engine.get_effective_h3_text_encoder_mode(config.h3_text_encoder_mode)
        with self._manager.lock:
            calc = self._manager.calculator
            calc.load_quants = {
                cid: resolve_load_quant(cid, config, self.hardware) for cid in COMPONENTS
            }
            calc.h3_encoder_size_gb = {
                H3TextEncoderMode.CLIPPROJ_8B: 9.4,
                H3TextEncoderMode.CLIPPROJ_4B: 5.0,
            }.get(mode)
            calc.account_cpu_shadows = self.hardware.effective_engine == EngineMode.CUDA

    def get_acceleration_config(self) -> AccelerationConfig:
        with self._lock:
            return self._accel_config

    def set_acceleration_config(self, config: AccelerationConfig) -> AccelerationConfig:
        with self._lock:
            self._configure_loading(config)
            self._accel_config = config
            self.cuda_engine.set_h3_text_encoder_mode(config.h3_text_encoder_mode)
            return self._accel_config

    def resolve_plan_for_feature(
        self,
        feature_id: FeatureId,
        execution_tier: StorageTier = StorageTier.VRAM,
    ) -> ResolvedAccelerationPlan:
        with self._lock:
            cfg = self._accel_config
        spec = FEATURES[feature_id]
        return resolve_acceleration_plan(
            cfg,
            self.hardware,
            is_distilled_flash=spec.is_distilled_flash,
            execution_tier=execution_tier,
            num_steps=spec.default_steps,
        )

    def execute_job(self, ctx: JobContext, report: ProgressReporter) -> list[Path]:
        with self._lock:
            cfg = self._accel_config
        if self.hardware.effective_engine == EngineMode.CUDA:
            return self.cuda_engine.execute(ctx, report, cfg)
        return self.mock_engine.execute(ctx, report, cfg)
