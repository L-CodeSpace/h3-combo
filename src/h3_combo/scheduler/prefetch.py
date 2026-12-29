from __future__ import annotations

import importlib
import importlib.util
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.acceleration import (
    AccelerationConfig,
    H3TextEncoderMode,
    resolve_h3_text_encoder_mode,
)
from h3_combo.acceleration.quantization import resolve_load_quant
from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    FeatureId,
    ResolvedComponentSource,
    StorageTier,
    resolve_component_source,
)
from h3_combo.config import AppSettings, EngineMode, HardwareProfile
from h3_combo.pipelines.clipproj import (
    CLIPPROJ_REPO_ID,
    QWEN3_VL_4B_REPO_ID,
    QWEN3_VL_4B_SIZE_GB,
    clipproj_weight_file_for_mode,
)
from h3_combo.scheduler.activity import (
    ActivityEventLevel,
    ActivityPhase,
    ServerActivityTracker,
)

logger = logging.getLogger(__name__)


class PrefetchStatus(BaseModel):
    """独立后台预下载通道的实时状态（单任务制，0 显存占用，与生成完全并行）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    active: bool = Field(description="当前是否正在执行后台预下载。")
    feature_id: FeatureId | None = Field(default=None, description="正在预下载的功能 ID。")
    feature_name: str | None = Field(default=None, description="正在预下载的功能中文名。")
    component_id: ComponentId | None = Field(default=None, description="正在下载的组件 ID。")
    component_name: str | None = Field(default=None, description="正在下载的组件中文名。")
    progress: float = Field(default=0.0, ge=0.0, le=1.0, description="总下载进度（0.0~1.0）。")
    downloaded_gb: float = Field(default=0.0, ge=0.0, description="当前已下载体积（GB）。")
    total_gb: float = Field(default=0.0, ge=0.0, description="本次需下载总体积（GB）。")
    speed_mb_s: float | None = Field(default=None, description="当前实时下载速度（MB/s）。")
    eta_seconds: float | None = Field(default=None, description="预计下载剩余秒数。")
    message: str = Field(default="无预下载任务", description="人类可读的实时下载播报。")
    queued_features: list[FeatureId] = Field(
        default_factory=list,
        description="后台串行排队等待预下载的功能列表（按点击顺序依次下载）。",
    )
    last_error: str | None = Field(default=None, description="最近一次预下载错误（无则为 null）。")
    updated_at: datetime = Field(description="状态更新时间（UTC）。")


class BackgroundPrefetchManager:
    """单任务后台模型权重预下载管理器。

    设计约束：
    - 仅拉取缺失权重到磁盘缓存（cache_dir），0 显存占用、不加载进 RAM，与 GPU 生成完全并行；
    - 同一时刻最多执行 1 个功能的预下载任务，避免抢占 Colab 带宽；
    - 同时维护磁盘缓存标记（.h3_cached/<component_id>.done）并兼容真卡 HF Hub 缓存检测。
    """

    def __init__(
        self,
        settings: AppSettings,
        hardware: HardwareProfile,
        *,
        activity: ServerActivityTracker | None = None,
        accel_config_getter: Callable[[], AccelerationConfig] | None = None,
    ) -> None:
        self._settings = settings
        self._hardware = hardware
        self._activity = activity
        self._accel_config_getter = accel_config_getter
        self._marker_dir = settings.cache_dir / ".h3_cached"
        self._marker_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._active_thread: threading.Thread | None = None
        self._queued_features: deque[FeatureId] = deque()
        self._queued_loaded_snapshot: dict[FeatureId, set[ComponentId]] = {}
        self._hf_probe_cache: dict[tuple[ComponentId, str], tuple[float, bool]] = {}
        self._status = PrefetchStatus(
            active=False,
            message="无预下载任务",
            updated_at=datetime.now(UTC),
        )

    def get_effective_h3_text_encoder_mode(self) -> H3TextEncoderMode:
        """结合当前加速配置与硬件档位解析生效的 H3 文本编码器模式。"""
        requested = (
            self._accel_config_getter().h3_text_encoder_mode
            if self._accel_config_getter is not None
            else H3TextEncoderMode.AUTO
        )
        resolved, _ = resolve_h3_text_encoder_mode(requested, self._hardware)
        return resolved

    def _probe_cache_key(self, component_id: ComponentId) -> tuple[ComponentId, str]:
        source = self.resolve_source(component_id)
        mode = ""
        if component_id == ComponentId.H3_TEXT_ENCODER:
            mode = self.get_effective_h3_text_encoder_mode().value
        return (component_id, f"{mode}:{source.repo_id}:{source.weight_file}")

    def stop(self, timeout_s: float = 3.0) -> None:
        self._stop_event.set()
        with self._lock:
            thread = self._active_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)

    def _marker_path(self, component_id: ComponentId) -> Path:
        return self._marker_dir / f"{component_id.value}.done"

    def mark_component_cached(self, component_id: ComponentId) -> None:
        """在组件下载完成后写入轻量本地缓存标记，便于即时查询就绪状态。"""
        try:
            self._marker_dir.mkdir(parents=True, exist_ok=True)
            self._marker_path(component_id).write_text(
                datetime.now(UTC).isoformat(),
                encoding="utf-8",
            )
            with self._lock:
                self._hf_probe_cache[self._probe_cache_key(component_id)] = (
                    time.monotonic(),
                    True,
                )
        except OSError as exc:
            logger.debug("写入缓存标记失败（%s）：%s", component_id.value, exc)

    def is_component_cached(self, component_id: ComponentId) -> bool:
        """判断单个底层组件权重是否已存在于本地磁盘缓存中。

        在 MOCK 模式下直接信任 `.done` 标记；在真实 CUDA 模式下始终通过 HF 本地缓存探测
        （带 15 秒内存节流）校验真实权重文件存在且非空，若 `.done` 指向已删除的失效缓存则自动清理。
        """
        marker = self._marker_path(component_id)
        if self._hardware.effective_engine != EngineMode.CUDA:
            return marker.is_file()

        cache_key = self._probe_cache_key(component_id)
        now = time.monotonic()
        with self._lock:
            cached_probe = self._hf_probe_cache.get(cache_key)
            if cached_probe is not None and now - cached_probe[0] < 15.0:
                return cached_probe[1]

        found = self._probe_hf_local_cache(component_id)
        if not found and marker.is_file():
            try:
                marker.unlink()
                logger.info(
                    "检测到失效的本地缓存标记 %s（实际权重文件缺失），已自动清理。",
                    marker.name,
                )
            except OSError:
                pass
        with self._lock:
            self._hf_probe_cache[cache_key] = (now, found)
        return found

    def resolve_source(self, component_id: ComponentId) -> ResolvedComponentSource:
        """结合当前显卡显存、FP8 算力与用户仓库覆写配置解析组件的真实下载来源与体积。"""
        spec = COMPONENTS[component_id]
        supports_bnb = (
            importlib.util.find_spec("bitsandbytes") is not None
            if self._hardware.cuda_available
            else True
        )
        return resolve_component_source(
            spec,
            quant=(
                resolve_load_quant(component_id, self._accel_config_getter(), self._hardware)
                if self._accel_config_getter
                else spec.default_quant
            ),
            supports_fp8=self._hardware.supports_fp8,
            total_vram_gb=self._hardware.total_vram_gb,
            supports_bnb_4bit=supports_bnb,
            repo_overrides=self._settings.component_repo_overrides,
        )

    def _probe_hf_file_cached(self, repo_id: str, filename: str) -> bool:
        try:
            hf_hub = importlib.import_module("huggingface_hub")
            local_file = hf_hub.hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=str(self._settings.cache_dir),
                local_files_only=True,
            )
            local_path = Path(local_file)
            return local_path.is_file() and local_path.stat().st_size > 0
        except Exception:
            return False

    def _probe_hf_repo_cached(self, repo_id: str, subfolder: str | None = None) -> bool:
        try:
            hf_hub = importlib.import_module("huggingface_hub")
            allow_patterns = [f"{subfolder}/*"] if subfolder else None
            local_dir = hf_hub.snapshot_download(
                repo_id=repo_id,
                allow_patterns=allow_patterns,
                cache_dir=str(self._settings.cache_dir),
                local_files_only=True,
            )
            target = Path(local_dir) / subfolder if subfolder else Path(local_dir)
            return target.is_dir() and any(target.iterdir())
        except Exception:
            return False

    def get_component_missing_download_gb(self, component_id: ComponentId) -> float:
        """精确估算指定组件在当前模式下实际仍需从 HF 下载的体积（GB）。"""
        if component_id == ComponentId.H3_TEXT_ENCODER:
            te_mode = self.get_effective_h3_text_encoder_mode()
            if te_mode == H3TextEncoderMode.CLIPPROJ_8B:
                proj_file, proj_gb = clipproj_weight_file_for_mode(te_mode)
                missing_gb = 0.0
                if self._hardware.effective_engine != EngineMode.CUDA:
                    if not self.is_component_cached(ComponentId.QWEN_IMAGE_21_TEXT_ENCODER):
                        missing_gb += self.resolve_source(
                            ComponentId.QWEN_IMAGE_21_TEXT_ENCODER
                        ).download_gb
                    missing_gb += proj_gb
                    return round(missing_gb, 2)
                if not self._probe_hf_local_cache(ComponentId.QWEN_IMAGE_21_TEXT_ENCODER):
                    missing_gb += self.resolve_source(
                        ComponentId.QWEN_IMAGE_21_TEXT_ENCODER
                    ).download_gb
                if not self._probe_hf_file_cached(CLIPPROJ_REPO_ID, proj_file):
                    missing_gb += proj_gb
                return round(missing_gb, 2)
            if te_mode == H3TextEncoderMode.CLIPPROJ_4B:
                proj_file, proj_gb = clipproj_weight_file_for_mode(te_mode)
                if self._hardware.effective_engine != EngineMode.CUDA:
                    return round(QWEN3_VL_4B_SIZE_GB + proj_gb, 2)
                missing_gb = 0.0
                if not self._probe_hf_repo_cached(QWEN3_VL_4B_REPO_ID):
                    missing_gb += QWEN3_VL_4B_SIZE_GB
                if not self._probe_hf_file_cached(CLIPPROJ_REPO_ID, proj_file):
                    missing_gb += proj_gb
                return round(missing_gb, 2)
        return self.resolve_source(component_id).download_gb

    def _probe_hf_local_cache(self, component_id: ComponentId) -> bool:
        if component_id == ComponentId.H3_TEXT_ENCODER:
            te_mode = self.get_effective_h3_text_encoder_mode()
            if te_mode == H3TextEncoderMode.CLIPPROJ_8B:
                proj_file, _ = clipproj_weight_file_for_mode(te_mode)
                has_base = self._probe_hf_local_cache(ComponentId.QWEN_IMAGE_21_TEXT_ENCODER)
                has_proj = self._probe_hf_file_cached(CLIPPROJ_REPO_ID, proj_file)
                if has_base and has_proj:
                    self.mark_component_cached(component_id)
                    return True
                return False
            if te_mode == H3TextEncoderMode.CLIPPROJ_4B:
                proj_file, _ = clipproj_weight_file_for_mode(te_mode)
                has_base = self._probe_hf_repo_cached(QWEN3_VL_4B_REPO_ID)
                has_proj = self._probe_hf_file_cached(CLIPPROJ_REPO_ID, proj_file)
                if has_base and has_proj:
                    self.mark_component_cached(component_id)
                    return True
                return False

        src = self.resolve_source(component_id)
        if src.weight_file:
            if self._probe_hf_file_cached(src.repo_id, src.weight_file):
                self.mark_component_cached(component_id)
                return True
            return False
        if self._probe_hf_repo_cached(src.repo_id, src.subfolder):
            self.mark_component_cached(component_id)
            return True
        return False

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._active_thread is not None or bool(self._queued_features)

    def get_status(self) -> PrefetchStatus:
        with self._lock:
            return self._status

    def get_missing_components(
        self,
        feature_id: FeatureId,
        *,
        loaded_components: set[ComponentId] | None = None,
    ) -> list[ComponentId]:
        """返回指定功能尚未加载且尚未缓存到硬盘的依赖组件列表。"""
        loaded = loaded_components or set()
        missing: list[ComponentId] = []
        for cid in FEATURES[feature_id].dependencies:
            if cid in loaded:
                continue
            if not self.is_component_cached(cid):
                missing.append(cid)
        return missing

    def start_prefetch(
        self,
        feature_id: FeatureId,
        *,
        loaded_components: set[ComponentId] | None = None,
    ) -> tuple[PrefetchStatus, bool]:
        """启动后台串行预下载（支持连续点击多个模型自动排队依次下载，0 显存不撞车）。

        返回 `(PrefetchStatus, started_async)`：
        - 若所有依赖已在本地缓存或已加载，直接返回 `(status, False)`；
        - 若当前已有另一功能正在预下载，自动加入后台串行队列并立即返回 `(status, True)`；
        - 若当前正好在预下载或已排队同一功能，幂等返回当前进度 `(status, True)`。
        """
        with self._lock:
            spec = FEATURES[feature_id]
            if self._status.active:
                if self._status.feature_id == feature_id or feature_id in self._queued_features:
                    return self._status, True
                missing = self.get_missing_components(
                    feature_id,
                    loaded_components=loaded_components,
                )
                if not missing:
                    done_status = PrefetchStatus(
                        active=False,
                        feature_id=feature_id,
                        feature_name=spec.display_name,
                        progress=1.0,
                        downloaded_gb=0.0,
                        total_gb=0.0,
                        queued_features=list(self._queued_features),
                        message=f"{spec.display_name} 权重已在本地缓存，无需重复下载。",
                        updated_at=datetime.now(UTC),
                    )
                    return done_status, False
                self._queued_features.append(feature_id)
                self._queued_loaded_snapshot[feature_id] = set(loaded_components or ())
                queue_pos = len(self._queued_features)
                self._status = self._status.model_copy(
                    update={
                        "queued_features": list(self._queued_features),
                        "updated_at": datetime.now(UTC),
                    }
                )
                if self._activity is not None:
                    self._activity.record_event(
                        level=ActivityEventLevel.INFO,
                        phase=ActivityPhase.DOWNLOADING,
                        feature_id=feature_id,
                        message=(f"已加入后台预下载队列（第 {queue_pos} 位）：{spec.display_name}"),
                    )
                return self._status, True

            missing = self.get_missing_components(
                feature_id,
                loaded_components=loaded_components,
            )
            if not missing:
                self._status = PrefetchStatus(
                    active=False,
                    feature_id=feature_id,
                    feature_name=spec.display_name,
                    progress=1.0,
                    downloaded_gb=0.0,
                    total_gb=0.0,
                    message=f"{spec.display_name} 权重已在本地缓存，无需重复下载。",
                    updated_at=datetime.now(UTC),
                )
                return self._status, False

            total_gb = round(
                sum(self.get_component_missing_download_gb(cid) for cid in missing),
                2,
            )
            self._status = PrefetchStatus(
                active=True,
                feature_id=feature_id,
                feature_name=spec.display_name,
                component_id=missing[0],
                component_name=COMPONENTS[missing[0]].display_name,
                progress=0.0,
                downloaded_gb=0.0,
                total_gb=total_gb,
                queued_features=list(self._queued_features),
                message=(
                    f"正在后台预下载 {spec.display_name}（共 {total_gb:.1f} GB，不影响当前生成）"
                ),
                updated_at=datetime.now(UTC),
            )
            if self._activity is not None:
                self._activity.update_prefetch(
                    feature_id=feature_id,
                    component_id=missing[0],
                    component_name=COMPONENTS[missing[0]].display_name,
                    progress=0.0,
                    downloaded_gb=0.0,
                    total_gb=total_gb,
                    message=self._status.message,
                )
                self._activity.record_event(
                    level=ActivityEventLevel.INFO,
                    phase=ActivityPhase.DOWNLOADING,
                    feature_id=feature_id,
                    message=f"开始后台预下载 {spec.display_name}（约 {total_gb:.1f} GB）",
                )

            worker = threading.Thread(
                target=self._run_prefetch_loop,
                args=(feature_id, list(missing), total_gb),
                name=f"h3-prefetch-{feature_id.value}",
                daemon=True,
            )
            self._active_thread = worker
            worker.start()
            return self._status, True

    def _update_progress(
        self,
        *,
        feature_id: FeatureId,
        component_id: ComponentId,
        progress: float,
        downloaded_gb: float,
        total_gb: float,
        speed_mb_s: float | None,
        eta_seconds: float | None,
        message: str,
    ) -> None:
        spec = FEATURES[feature_id]
        comp_spec = COMPONENTS[component_id]
        with self._lock:
            self._status = PrefetchStatus(
                active=True,
                feature_id=feature_id,
                feature_name=spec.display_name,
                component_id=component_id,
                component_name=comp_spec.display_name,
                progress=min(max(progress, 0.0), 1.0),
                downloaded_gb=round(downloaded_gb, 3),
                total_gb=round(total_gb, 3),
                speed_mb_s=round(speed_mb_s, 1) if speed_mb_s is not None else None,
                eta_seconds=round(eta_seconds, 1) if eta_seconds is not None else None,
                queued_features=list(self._queued_features),
                message=message,
                updated_at=datetime.now(UTC),
            )
        if self._activity is not None:
            self._activity.update_prefetch(
                feature_id=feature_id,
                component_id=component_id,
                component_name=comp_spec.display_name,
                progress=progress,
                downloaded_gb=downloaded_gb,
                total_gb=total_gb,
                speed_mb_s=speed_mb_s,
                eta_seconds=eta_seconds,
                message=message,
            )

    def _run_prefetch_loop(
        self,
        first_feature_id: FeatureId,
        first_missing: list[ComponentId],
        first_total_gb: float,
    ) -> None:
        cur_fid: FeatureId | None = first_feature_id
        cur_missing: list[ComponentId] = first_missing
        cur_total_gb: float = first_total_gb
        try:
            while cur_fid is not None and not self._stop_event.is_set():
                self._run_prefetch_one(cur_fid, cur_missing, cur_total_gb)
                cur_fid = None
                while not self._stop_event.is_set():
                    with self._lock:
                        if not self._queued_features:
                            break
                        next_fid = self._queued_features.popleft()
                        loaded_snap = self._queued_loaded_snapshot.pop(next_fid, set())
                    next_missing = self.get_missing_components(
                        next_fid,
                        loaded_components=loaded_snap,
                    )
                    if not next_missing:
                        continue
                    next_total = round(
                        sum(self.get_component_missing_download_gb(c) for c in next_missing),
                        2,
                    )
                    next_spec = FEATURES[next_fid]
                    with self._lock:
                        self._status = PrefetchStatus(
                            active=True,
                            feature_id=next_fid,
                            feature_name=next_spec.display_name,
                            component_id=next_missing[0],
                            component_name=COMPONENTS[next_missing[0]].display_name,
                            progress=0.0,
                            downloaded_gb=0.0,
                            total_gb=next_total,
                            queued_features=list(self._queued_features),
                            message=(
                                f"正在后台预下载 {next_spec.display_name}"
                                f"（共 {next_total:.1f} GB，不影响当前生成）"
                            ),
                            updated_at=datetime.now(UTC),
                        )
                    if self._activity is not None:
                        self._activity.record_event(
                            level=ActivityEventLevel.INFO,
                            phase=ActivityPhase.DOWNLOADING,
                            feature_id=next_fid,
                            message=(
                                f"开始队列预下载 {next_spec.display_name}（约 {next_total:.1f} GB）"
                            ),
                        )
                    cur_fid = next_fid
                    cur_missing = next_missing
                    cur_total_gb = next_total
                    break
        finally:
            if self._activity is not None:
                self._activity.clear_prefetch()
            with self._lock:
                self._queued_features.clear()
                self._queued_loaded_snapshot.clear()
                if self._status.active:
                    self._status = self._status.model_copy(
                        update={
                            "active": False,
                            "queued_features": [],
                            "updated_at": datetime.now(UTC),
                        }
                    )
                self._active_thread = None

    def _run_prefetch_one(
        self,
        feature_id: FeatureId,
        missing: list[ComponentId],
        total_gb: float,
    ) -> None:
        feat_spec = FEATURES[feature_id]
        done_gb = 0.0
        try:
            for cid in missing:
                if self._stop_event.is_set():
                    return
                comp_spec = COMPONENTS[cid]
                comp_size = self.get_component_missing_download_gb(cid)
                src = self.resolve_source(cid)

                if self._hardware.effective_engine == EngineMode.CUDA:
                    from h3_combo.pipelines.hf_progress import (
                        download_hf_component_with_progress,
                    )

                    def _make_progress_cb(
                        _cid: ComponentId,
                        _comp_name: str,
                        _base_gb: float,
                        _part_sz: float,
                    ) -> Callable[..., None]:
                        def _on_prefetch_progress(
                            frac: float,
                            _comp_dl_gb: float,
                            _comp_tot_gb: float,
                            speed_mb_s: float | None,
                            eta_s: float | None,
                            fname: str,
                        ) -> None:
                            cur_done = _base_gb + _part_sz * frac
                            overall = min(cur_done / max(total_gb, 1e-3), 1.0)
                            pct = overall * 100.0
                            spd_txt = f" · {speed_mb_s:.1f} MB/s" if speed_mb_s is not None else ""
                            self._update_progress(
                                feature_id=feature_id,
                                component_id=_cid,
                                progress=overall,
                                downloaded_gb=cur_done,
                                total_gb=total_gb,
                                speed_mb_s=speed_mb_s,
                                eta_seconds=eta_s,
                                message=(
                                    f"后台预下载 {feat_spec.display_name}"
                                    f"（{_comp_name} · {fname} · {pct:.1f}% · "
                                    f"{cur_done:.2f}/{total_gb:.2f} GB{spd_txt}）"
                                ),
                            )

                        return _on_prefetch_progress

                    te_mode = (
                        self.get_effective_h3_text_encoder_mode()
                        if cid == ComponentId.H3_TEXT_ENCODER
                        else H3TextEncoderMode.FULL_32B
                    )
                    if cid == ComponentId.H3_TEXT_ENCODER and te_mode in (
                        H3TextEncoderMode.CLIPPROJ_8B,
                        H3TextEncoderMode.CLIPPROJ_4B,
                    ):
                        proj_file, proj_gb = clipproj_weight_file_for_mode(te_mode)
                        part_base = done_gb
                        if te_mode == H3TextEncoderMode.CLIPPROJ_8B:
                            if not self._probe_hf_local_cache(
                                ComponentId.QWEN_IMAGE_21_TEXT_ENCODER
                            ):
                                q_src = self.resolve_source(ComponentId.QWEN_IMAGE_21_TEXT_ENCODER)
                                download_hf_component_with_progress(
                                    repo_id=q_src.repo_id,
                                    subfolder=q_src.subfolder,
                                    weight_file=q_src.weight_file,
                                    cache_dir=self._settings.cache_dir,
                                    token=self._settings.hf_token,
                                    component_id=ComponentId.QWEN_IMAGE_21_TEXT_ENCODER,
                                    component_name="Qwen3-VL-8B FP8（H3 共享编码器）",
                                    target_tier=StorageTier.DISK,
                                    estimated_total_gb=q_src.download_gb,
                                    on_progress=_make_progress_cb(
                                        cid,
                                        "Qwen3-VL-8B FP8",
                                        part_base,
                                        q_src.download_gb,
                                    ),
                                    stop_event=self._stop_event,
                                )
                                self.mark_component_cached(ComponentId.QWEN_IMAGE_21_TEXT_ENCODER)
                                part_base += q_src.download_gb
                        else:
                            if not self._probe_hf_repo_cached(QWEN3_VL_4B_REPO_ID):
                                download_hf_component_with_progress(
                                    repo_id=QWEN3_VL_4B_REPO_ID,
                                    subfolder=None,
                                    weight_file=None,
                                    cache_dir=self._settings.cache_dir,
                                    token=self._settings.hf_token,
                                    component_id=cid,
                                    component_name="Qwen3-VL-4B FP8（H3 4B ClipProj）",
                                    target_tier=StorageTier.DISK,
                                    estimated_total_gb=QWEN3_VL_4B_SIZE_GB,
                                    on_progress=_make_progress_cb(
                                        cid,
                                        "Qwen3-VL-4B FP8",
                                        part_base,
                                        QWEN3_VL_4B_SIZE_GB,
                                    ),
                                    stop_event=self._stop_event,
                                )
                                part_base += QWEN3_VL_4B_SIZE_GB

                        if not self._probe_hf_file_cached(CLIPPROJ_REPO_ID, proj_file):
                            download_hf_component_with_progress(
                                repo_id=CLIPPROJ_REPO_ID,
                                subfolder=None,
                                weight_file=proj_file,
                                cache_dir=self._settings.cache_dir,
                                token=self._settings.hf_token,
                                component_id=cid,
                                component_name=f"H3 {te_mode.value} 投影层",
                                target_tier=StorageTier.DISK,
                                estimated_total_gb=proj_gb,
                                on_progress=_make_progress_cb(
                                    cid,
                                    f"ClipProj ({proj_file})",
                                    part_base,
                                    proj_gb,
                                ),
                                stop_event=self._stop_event,
                            )
                    else:
                        download_hf_component_with_progress(
                            repo_id=src.repo_id,
                            subfolder=src.subfolder,
                            weight_file=src.weight_file,
                            cache_dir=self._settings.cache_dir,
                            token=self._settings.hf_token,
                            component_id=cid,
                            component_name=comp_spec.display_name,
                            target_tier=StorageTier.DISK,
                            estimated_total_gb=comp_size,
                            on_progress=_make_progress_cb(
                                cid,
                                comp_spec.display_name,
                                done_gb,
                                comp_size,
                            ),
                            stop_event=self._stop_event,
                        )
                else:
                    delay = min(self._settings.mock_step_delay_s, 0.15)
                    for step_frac in (0.35, 0.7, 1.0):
                        if self._stop_event.is_set():
                            return
                        cur_done = done_gb + comp_size * step_frac
                        overall = min(cur_done / max(total_gb, 1e-3), 1.0)
                        pct = overall * 100.0
                        self._update_progress(
                            feature_id=feature_id,
                            component_id=cid,
                            progress=overall,
                            downloaded_gb=cur_done,
                            total_gb=total_gb,
                            speed_mb_s=360.0,
                            eta_seconds=round((1.0 - overall) * 4.0, 1),
                            message=(
                                f"后台预下载 {feat_spec.display_name}（{comp_spec.display_name} · "
                                f"{pct:.0f}% · {cur_done:.1f}/{total_gb:.1f} GB · 360 MB/s）"
                            ),
                        )
                        if delay > 0:
                            time.sleep(delay)

                self.mark_component_cached(cid)
                done_gb += comp_size

            with self._lock:
                has_more = bool(self._queued_features)
                self._status = PrefetchStatus(
                    active=has_more,
                    feature_id=feature_id,
                    feature_name=feat_spec.display_name,
                    progress=1.0,
                    downloaded_gb=round(total_gb, 2),
                    total_gb=round(total_gb, 2),
                    queued_features=list(self._queued_features),
                    message=f"{feat_spec.display_name} 预下载完成，已就绪待载入。",
                    updated_at=datetime.now(UTC),
                )
            if self._activity is not None:
                self._activity.record_event(
                    level=ActivityEventLevel.SUCCESS,
                    phase=ActivityPhase.DOWNLOADING,
                    feature_id=feature_id,
                    message=f"后台预下载完成：{feat_spec.display_name}（已缓存至硬盘）",
                )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.exception("后台预下载失败（feature=%s）", feature_id.value)
            with self._lock:
                has_more = bool(self._queued_features)
                self._status = PrefetchStatus(
                    active=has_more,
                    feature_id=feature_id,
                    feature_name=feat_spec.display_name,
                    progress=0.0,
                    downloaded_gb=round(done_gb, 2),
                    total_gb=round(total_gb, 2),
                    queued_features=list(self._queued_features),
                    message=f"{feat_spec.display_name} 预下载失败",
                    last_error=err_msg,
                    updated_at=datetime.now(UTC),
                )
            if self._activity is not None:
                self._activity.record_event(
                    level=ActivityEventLevel.ERROR,
                    phase=ActivityPhase.ERROR,
                    feature_id=feature_id,
                    message=f"后台预下载失败（{feat_spec.display_name}）：{err_msg}",
                    set_last_error=True,
                )
