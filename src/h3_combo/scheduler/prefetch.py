from __future__ import annotations

import importlib
import importlib.util
import logging
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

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
from h3_combo.scheduler.activity import (
    ActivityEventLevel,
    ActivityPhase,
    ServerActivityTracker,
)
from h3_combo.scheduler.errors import PrefetchBusyError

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
    ) -> None:
        self._settings = settings
        self._hardware = hardware
        self._activity = activity
        self._marker_dir = settings.cache_dir / ".h3_cached"
        self._marker_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._active_thread: threading.Thread | None = None
        self._hf_probe_cache: dict[ComponentId, tuple[float, bool]] = {}
        self._status = PrefetchStatus(
            active=False,
            message="无预下载任务",
            updated_at=datetime.now(UTC),
        )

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
                self._hf_probe_cache[component_id] = (time.monotonic(), True)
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

        now = time.monotonic()
        with self._lock:
            cached_probe = self._hf_probe_cache.get(component_id)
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
            self._hf_probe_cache[component_id] = (now, found)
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
            quant=spec.default_quant,
            supports_fp8=self._hardware.supports_fp8,
            total_vram_gb=self._hardware.total_vram_gb,
            supports_bnb_4bit=supports_bnb,
            repo_overrides=self._settings.component_repo_overrides,
        )

    def _probe_hf_local_cache(self, component_id: ComponentId) -> bool:
        src = self.resolve_source(component_id)
        try:
            hf_hub = importlib.import_module("huggingface_hub")
            if src.weight_file:
                local_file = hf_hub.hf_hub_download(
                    repo_id=src.repo_id,
                    filename=src.weight_file,
                    cache_dir=str(self._settings.cache_dir),
                    local_files_only=True,
                )
                local_path = Path(local_file)
                if local_path.is_file() and local_path.stat().st_size > 0:
                    self.mark_component_cached(component_id)
                    return True
                return False

            allow_patterns = [f"{src.subfolder}/*"] if src.subfolder else None
            local_dir = hf_hub.snapshot_download(
                repo_id=src.repo_id,
                allow_patterns=allow_patterns,
                cache_dir=str(self._settings.cache_dir),
                local_files_only=True,
            )
            target = Path(local_dir) / src.subfolder if src.subfolder else Path(local_dir)
            if target.is_dir() and any(target.iterdir()):
                self.mark_component_cached(component_id)
                return True
        except Exception:
            return False
        return False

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
        """启动单个功能的后台预下载（单任务制）。

        返回 `(PrefetchStatus, started_async)`：
        - 若所有依赖已在本地缓存或已加载，直接返回 `(status, False)`；
        - 若当前已有另一功能正在预下载，抛出 `PrefetchBusyError`；
        - 若当前正好在预下载同一功能，幂等返回当前进度 `(status, True)`。
        """
        with self._lock:
            if self._status.active:
                if self._status.feature_id == feature_id:
                    return self._status, True
                assert self._status.feature_id is not None
                raise PrefetchBusyError(self._status.feature_id)

            missing = self.get_missing_components(
                feature_id,
                loaded_components=loaded_components,
            )
            spec = FEATURES[feature_id]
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
                sum(self.resolve_source(cid).download_gb for cid in missing),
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
                target=self._run_prefetch,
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

    def _make_prefetch_tqdm_class(
        self,
        *,
        feature_id: FeatureId,
        component_id: ComponentId,
        base_done_gb: float,
        comp_size_gb: float,
        total_gb: float,
    ) -> type[Any]:
        parent = self
        comp_name = COMPONENTS[component_id].display_name
        feat_name = FEATURES[feature_id].display_name

        class _PrefetchTqdm:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                del args
                self.total: float = float(kwargs.get("total") or 0.0)
                self.n: float = float(kwargs.get("initial") or 0.0)
                self._started = time.monotonic()
                self._last_emit = 0.0

            def update(self, n: float = 1.0) -> None:
                self.n += float(n)
                now = time.monotonic()
                if now - self._last_emit < 0.25 and (self.total <= 0 or self.n < self.total):
                    return
                self._last_emit = now
                elapsed = max(now - self._started, 1e-3)
                speed_mb_s = (self.n / (1024.0 * 1024.0)) / elapsed
                frac = min(self.n / self.total, 1.0) if self.total > 0 else 0.0
                done_gb = base_done_gb + comp_size_gb * frac
                overall_frac = min(done_gb / max(total_gb, 1e-3), 1.0)
                rem_mb = max(total_gb - done_gb, 0.0) * 1024.0
                eta_s = rem_mb / speed_mb_s if speed_mb_s > 0.1 else None
                pct = overall_frac * 100.0
                parent._update_progress(
                    feature_id=feature_id,
                    component_id=component_id,
                    progress=overall_frac,
                    downloaded_gb=done_gb,
                    total_gb=total_gb,
                    speed_mb_s=speed_mb_s,
                    eta_seconds=eta_s,
                    message=(
                        f"后台预下载 {feat_name}（{comp_name} · {pct:.0f}% · "
                        f"{done_gb:.1f}/{total_gb:.1f} GB · {speed_mb_s:.0f} MB/s）"
                    ),
                )

            def close(self) -> None:
                return None

            def __enter__(self) -> _PrefetchTqdm:
                return self

            def __exit__(self, *_exc: Any) -> None:
                self.close()

            @classmethod
            def get_lock(cls) -> threading.RLock:
                return threading.RLock()

            @classmethod
            def set_lock(cls, _lock: Any) -> None:
                return None

        return _PrefetchTqdm

    def _run_prefetch(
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
                src = self.resolve_source(cid)
                comp_size = src.download_gb

                if self._hardware.effective_engine == EngineMode.CUDA:
                    from h3_combo.pipelines.hf_progress import (
                        download_hf_component_with_progress,
                    )

                    def _on_prefetch_progress(
                        frac: float,
                        _comp_dl_gb: float,
                        _comp_tot_gb: float,
                        speed_mb_s: float | None,
                        eta_s: float | None,
                        fname: str,
                        _cid: ComponentId = cid,
                        _comp_name: str = comp_spec.display_name,
                        _base_gb: float = done_gb,
                        _comp_sz: float = comp_size,
                    ) -> None:
                        cur_done = _base_gb + _comp_sz * frac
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
                        on_progress=_on_prefetch_progress,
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
                self._status = PrefetchStatus(
                    active=False,
                    feature_id=feature_id,
                    feature_name=feat_spec.display_name,
                    progress=1.0,
                    downloaded_gb=round(total_gb, 2),
                    total_gb=round(total_gb, 2),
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
                self._status = PrefetchStatus(
                    active=False,
                    feature_id=feature_id,
                    feature_name=feat_spec.display_name,
                    progress=0.0,
                    downloaded_gb=round(done_gb, 2),
                    total_gb=round(total_gb, 2),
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
        finally:
            if self._activity is not None:
                self._activity.clear_prefetch()
            with self._lock:
                self._active_thread = None
