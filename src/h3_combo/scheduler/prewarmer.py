"""后台 Linux Page Cache 权重预热器：在当前任务推理期间低优先级预热下一异模型权重。"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import psutil

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe
from h3_combo.tela_assets import Weight

logger = logging.getLogger(__name__)

Recipe = ImageRecipe | VideoRecipe
PrewarmSource = Literal["auto", "manual"]

DEFAULT_MIN_FREE_RAM_BYTES: int = 12 * 2**30
DEFAULT_MANUAL_MIN_AVAILABLE_RAM_BYTES: int = 8 * 2**30
DEFAULT_MANUAL_CACHE_BUDGET_BYTES: int = 21 * 2**30
DEFAULT_MANUAL_SKIP_HOT_RATIO: float = 0.90
DEFAULT_CHUNK_BYTES: int = 8 * 1024 * 1024
DEFAULT_BUSY_CHUNK_BYTES: int = 4 * 1024 * 1024
DEFAULT_CHUNK_SLEEP_S: float = 0.005
DEFAULT_BUSY_CHUNK_SLEEP_S: float = 0.012
DEFAULT_IDLE_MANUAL_SLEEP_S: float = 0.002
DEFAULT_DEDUP_TTL_S: float = 120.0
DEFAULT_HOTNESS_CACHE_TTL_S: float = 3.0

_PROT_READ = 1
_MAP_SHARED = 1
_MAP_FAILED = ctypes.c_void_p(-1).value
_LIBC_LOCK = threading.Lock()
_LIBC_INSTANCE: ctypes.CDLL | None = None
_LIBC_INIT_DONE = False


def _get_linux_libc() -> ctypes.CDLL | None:
    """延迟加载 Linux libc 的 mmap / munmap / mincore 绑定（非 Linux 返回 None）。"""
    global _LIBC_INIT_DONE, _LIBC_INSTANCE
    if not sys.platform.startswith("linux"):
        return None
    if _LIBC_INIT_DONE:
        return _LIBC_INSTANCE
    with _LIBC_LOCK:
        if _LIBC_INIT_DONE:
            return _LIBC_INSTANCE
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.mmap.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_longlong,
            ]
            libc.mmap.restype = ctypes.c_void_p
            libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.munmap.restype = ctypes.c_int
            libc.mincore.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_ubyte),
            ]
            libc.mincore.restype = ctypes.c_int
            _LIBC_INSTANCE = libc
        except Exception:
            _LIBC_INSTANCE = None
        _LIBC_INIT_DONE = True
        return _LIBC_INSTANCE


def sample_file_page_cache_ratio(
    path: Path,
    *,
    max_windows: int = 16,
    window_bytes: int = 1024 * 1024,
) -> float | None:
    """通过 Linux mincore(2) 零 I/O 抽样检测单个文件在操作系统 Page Cache 中的驻留比例 (0~1)。"""
    libc = _get_linux_libc()
    if libc is None:
        return None
    try:
        resolved = path.resolve()
        size = resolved.stat().st_size
    except OSError:
        return None
    if size <= 0:
        return 0.0

    page_size = int(os.sysconf("SC_PAGESIZE")) if hasattr(os, "sysconf") else 4096
    win_len = max(page_size, (window_bytes // page_size) * page_size)
    if size <= win_len * max_windows:
        offsets = list(range(0, size, win_len))
    else:
        step = max(win_len, ((size - win_len) // max(max_windows - 1, 1) // page_size) * page_size)
        offsets = [min(i * step, max(0, size - page_size)) for i in range(max_windows)]
        offsets = sorted({(off // page_size) * page_size for off in offsets})

    resident_pages = 0
    total_pages = 0
    try:
        fd = os.open(resolved, os.O_RDONLY)
    except OSError:
        return None
    try:
        for off in offsets:
            span = min(win_len, size - off)
            if span <= 0:
                continue
            n_pages = (span + page_size - 1) // page_size
            ptr = libc.mmap(None, span, _PROT_READ, _MAP_SHARED, fd, off)
            if not ptr or ptr == _MAP_FAILED:
                continue
            try:
                vec = (ctypes.c_ubyte * n_pages)()
                if libc.mincore(ptr, span, vec) == 0:
                    resident_pages += sum(1 for b in vec if b & 1)
                    total_pages += n_pages
            finally:
                libc.munmap(ptr, span)
    finally:
        os.close(fd)

    if total_pages == 0:
        return None
    return round(resident_pages / total_pages, 4)


def estimate_recipe_page_cache_hotness(
    recipe: Recipe,
    *,
    resolve_paths_fn: Callable[[Recipe], Sequence[Path]] | None = None,
    sample_fn: Callable[[Path], float | None] | None = None,
) -> float | None:
    """按文件大小加权计算配方核心权重在 Linux Page Cache 中的平均驻留率 (0.0~1.0)。"""
    resolver = resolve_paths_fn or resolve_cached_weight_paths
    sampler = sample_fn or sample_file_page_cache_ratio
    try:
        paths = list(resolver(recipe))
    except Exception:
        return None
    if not paths:
        return None

    weighted_sum = 0.0
    total_weight = 0
    for path in paths:
        try:
            fsize = path.stat().st_size
        except OSError:
            continue
        if fsize <= 0:
            continue
        ratio = sampler(path)
        if ratio is None:
            return None
        weighted_sum += ratio * fsize
        total_weight += fsize

    if total_weight <= 0:
        return None
    return round(max(0.0, min(1.0, weighted_sum / total_weight)), 4)


def resolve_recipe_weights(recipe: Recipe) -> tuple[Weight, ...]:
    """解析配方运行所需的权重清单（去重并保持主干/编码器优先顺序）。"""
    from h3_combo.tela_benchmark import NativeCase

    if isinstance(recipe, ImageRecipe):
        case = NativeCase.from_image(recipe, 1024, 1024)
    else:
        case = NativeCase.from_recipe(recipe, (1280, 768))

    seen: set[tuple[str, str, str]] = set()
    weights: list[Weight] = []
    for _, weight in case.weights():
        key = (weight.repo, weight.revision, weight.path)
        if key not in seen:
            seen.add(key)
            weights.append(weight)
    return tuple(weights)


def resolve_cached_weight_paths(recipe: Recipe) -> list[Path]:
    """将配方映射为本地 HuggingFace 缓存中已存在的 safetensors 文件路径（不触发下载）。"""
    try:
        hub: Any = importlib.import_module("huggingface_hub")
    except ModuleNotFoundError:
        return []

    paths: list[Path] = []
    seen: set[Path] = set()
    for weight in resolve_recipe_weights(recipe):
        try:
            cached = hub.try_to_load_from_cache(
                weight.repo,
                weight.path,
                revision=weight.revision,
            )
        except Exception:
            continue
        if not isinstance(cached, str):
            continue
        resolved = Path(cached).resolve()
        if resolved.is_file() and resolved not in seen:
            seen.add(resolved)
            paths.append(resolved)
    return paths


def _default_available_ram_bytes() -> int:
    """返回真正未占用（不含可回收 Page Cache）的空闲物理内存，避免自动预热驱逐当前任务缓存。"""
    vm = psutil.virtual_memory()
    return int(getattr(vm, "free", vm.available))


def _default_manual_available_ram_bytes() -> int:
    """返回含可回收页缓存的可用内存（手动预载允许内核按 LRU 淘汰更久未用的旧模型缓存）。"""
    return int(psutil.virtual_memory().available)


class WeightPageCachePrewarmer:
    """单后台守护线程的 Linux Page Cache 权重预热器（支持队列自动预热 + 用户手动预载）。"""

    def __init__(
        self,
        *,
        mock: bool = False,
        enabled: bool | None = None,
        min_free_ram_bytes: int = DEFAULT_MIN_FREE_RAM_BYTES,
        manual_min_available_ram_bytes: int = DEFAULT_MANUAL_MIN_AVAILABLE_RAM_BYTES,
        manual_cache_budget_bytes: int = DEFAULT_MANUAL_CACHE_BUDGET_BYTES,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        chunk_sleep_s: float = DEFAULT_CHUNK_SLEEP_S,
        dedup_ttl_s: float = DEFAULT_DEDUP_TTL_S,
        resolve_paths_fn: Callable[[Recipe], Sequence[Path]] | None = None,
        available_ram_fn: Callable[[], int] | None = None,
        manual_available_ram_fn: Callable[[], int] | None = None,
        is_gpu_busy_fn: Callable[[], bool] | None = None,
        sample_file_ratio_fn: Callable[[Path], float | None] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._mock = bool(mock)
        self._enabled = (os.name == "posix" and not mock) if enabled is None else bool(enabled)
        self._min_free_ram_bytes = max(0, int(min_free_ram_bytes))
        self._manual_min_available_ram_bytes = max(0, int(manual_min_available_ram_bytes))
        self._manual_cache_budget_bytes = max(0, int(manual_cache_budget_bytes))
        self._chunk_bytes = max(4096, int(chunk_bytes))
        self._chunk_sleep_s = max(0.0, float(chunk_sleep_s))
        self._dedup_ttl_s = max(0.0, float(dedup_ttl_s))
        self._resolve_paths_fn = resolve_paths_fn or resolve_cached_weight_paths
        self._available_ram_fn = available_ram_fn or _default_available_ram_bytes
        self._manual_available_ram_fn = (
            manual_available_ram_fn or _default_manual_available_ram_bytes
        )
        self._is_gpu_busy_fn = is_gpu_busy_fn
        self._sample_file_ratio_fn = sample_file_ratio_fn or sample_file_page_cache_ratio
        self._clock = clock_fn or time.monotonic

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stopped = False
        self._worker: threading.Thread | None = None

        self._generation = 0
        self._pending_target: Recipe | None = None
        self._pending_source: PrewarmSource = "auto"
        self._pending_model_id: str | None = None
        self._pending_label: str | None = None

        self._active_target: Recipe | None = None
        self._active_source: PrewarmSource | None = None
        self._active_model_id: str | None = None
        self._active_label: str | None = None
        self._active_gen = 0
        self._warming = False

        self._current_file: str | None = None
        self._files_done = 0
        self._files_total = 0
        self._bytes_done = 0
        self._bytes_total = 0
        self._speed_mib_s: float | None = None
        self._message = ""
        self._last_error: str | None = None

        self._warmed_at: dict[Path, float] = {}
        self._hotness_cache: dict[str, tuple[float, float]] = {}
        self._files_warmed = 0
        self._bytes_read = 0
        self._aborted_ram = 0
        self._aborted_superseded = 0

    def set_gpu_busy_fn(self, fn: Callable[[], bool] | None) -> None:
        with self._lock:
            self._is_gpu_busy_fn = fn

    def get_hotness(self, recipe: Recipe) -> float | None:
        """带 3s TTL 缓存的 Page Cache 驻留率探测（零磁盘读取）。"""
        key = recipe.model_dump_json()
        now = self._clock()
        with self._lock:
            cached = self._hotness_cache.get(key)
            if cached is not None and (now - cached[0]) < DEFAULT_HOTNESS_CACHE_TTL_S:
                return cached[1]
        ratio = estimate_recipe_page_cache_hotness(
            recipe,
            resolve_paths_fn=self._resolve_paths_fn,
            sample_fn=self._sample_file_ratio_fn,
        )
        if ratio is not None:
            with self._lock:
                self._hotness_cache[key] = (self._clock(), ratio)
        return ratio

    def invalidate_hotness_cache(self) -> None:
        with self._lock:
            self._hotness_cache.clear()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def status_snapshot(self) -> dict[str, Any]:
        """返回面向 UI 与 /system/models 的实时内存预载进度快照。"""
        with self._lock:
            active_running = self._warming and self._active_gen == self._generation
            active = active_running or self._pending_target is not None
            source = (
                self._active_source
                if active_running
                else (self._pending_source if self._pending_target is not None else None)
            )
            model_id = (
                self._active_model_id
                if active_running
                else (self._pending_model_id if self._pending_target is not None else None)
            )
            label = (
                self._active_label
                if active_running
                else (self._pending_label if self._pending_target is not None else None)
            )
            progress: float | None = None
            if self._bytes_total > 0:
                progress = round(min(1.0, max(0.0, self._bytes_done / self._bytes_total)), 4)
            elif active:
                progress = 0.0
            return {
                "active": active,
                "source": source,
                "model_id": model_id,
                "model_label": label,
                "current_file": self._current_file if active else None,
                "files_done": self._files_done,
                "files_total": self._files_total,
                "bytes_done": self._bytes_done,
                "bytes_total": self._bytes_total,
                "progress": progress,
                "speed_mib_s": (
                    round(self._speed_mib_s, 1) if (active and self._speed_mib_s) else None
                ),
                "message": self._message,
                "last_error": self._last_error,
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "warming": self._warming,
                "active_source": self._active_source,
                "active_target": self._active_target.label if self._active_target else None,
                "files_warmed": self._files_warmed,
                "bytes_read": self._bytes_read,
                "aborted_ram": self._aborted_ram,
                "aborted_superseded": self._aborted_superseded,
                "dedup_entries": len(self._warmed_at),
            }

    def _ensure_worker_locked(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="h3-pagecache-prewarmer",
                daemon=True,
            )
            self._worker.start()

    def schedule(self, recipe: Recipe) -> bool:
        """队列自动预热下一异模型；若用户手动预载正在进行则礼让不打断。"""
        if not self._enabled:
            return False
        with self._lock:
            if self._stopped:
                return False
            if (self._warming and self._active_source == "manual") or (
                self._pending_target is not None and self._pending_source == "manual"
            ):
                return False
            if self._warming and self._active_target == recipe and self._pending_target is None:
                return True
            if self._pending_target == recipe:
                return True
            self._generation += 1
            self._pending_target = recipe
            self._pending_source = "auto"
            self._pending_model_id = None
            self._pending_label = recipe.label
            self._ensure_worker_locked()
            self._cond.notify_all()
            return True

    def schedule_manual(
        self,
        recipe: Recipe,
        *,
        model_id: str,
        label: str,
    ) -> dict[str, Any]:
        """用户主动触发后台将指定模型权重读入 Linux Page Cache（支持并行推理时自适应节流）。"""
        if not self._enabled and not self._mock:
            with self._lock:
                self._last_error = None
                self._message = "当前非 Linux 环境，仅在 Linux / Colab CUDA 下支持内存页缓存预载。"
            return self.status_snapshot()
        with self._lock:
            if self._stopped:
                raise RuntimeError("内存预热器已停止。")
            self._generation += 1
            self._pending_target = recipe
            self._pending_source = "manual"
            self._pending_model_id = model_id
            self._pending_label = label
            self._current_file = None
            self._files_done = 0
            self._files_total = 0
            self._bytes_done = 0
            self._bytes_total = 0
            self._speed_mib_s = None
            self._last_error = None
            self._message = f"准备预载 {label} 到内存…"
            self._ensure_worker_locked()
            self._cond.notify_all()
        return self.status_snapshot()

    def cancel(self) -> None:
        """立即取消当前及待执行的预热任务（含手动与自动，保持线程可继续接收后续任务）。"""
        with self._lock:
            was_active = self._warming or self._pending_target is not None
            self._generation += 1
            self._pending_target = None
            self._pending_model_id = None
            self._pending_label = None
            if was_active:
                self._message = "已取消后台内存预载。"
                self._speed_mib_s = None
                self._current_file = None
            self._cond.notify_all()

    def cancel_auto(self) -> None:
        """仅取消队列自动预热；若当前为用户手动发起的预载则不受干扰继续运行。"""
        with self._lock:
            pending_is_auto = self._pending_target is not None and self._pending_source == "auto"
            active_is_auto = (
                self._warming
                and self._active_gen == self._generation
                and self._active_source == "auto"
            )
            if not pending_is_auto and not active_is_auto:
                return
            if pending_is_auto:
                self._pending_target = None
                self._pending_model_id = None
                self._pending_label = None
            if active_is_auto:
                self._generation += 1
                self._speed_mib_s = None
                self._current_file = None
            self._cond.notify_all()

    def stop(self, timeout_s: float = 2.0) -> None:
        """停止后台预热线程并释放等待状态。"""
        with self._lock:
            self._stopped = True
            self._generation += 1
            self._pending_target = None
            self._cond.notify_all()
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout_s)

    def wait_idle(self, timeout_s: float = 5.0) -> bool:
        """等待当前所有已提交预热任务结束（主要用于测试同步）。"""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._lock:
            while (self._warming or self._pending_target is not None) and not self._stopped:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def _has_ram_headroom(self, source: PrewarmSource) -> bool:
        try:
            if source == "manual":
                current = int(self._manual_available_ram_fn())
                threshold = self._manual_min_available_ram_bytes
            else:
                current = int(self._available_ram_fn())
                threshold = self._min_free_ram_bytes
        except Exception:
            return False
        else:
            return current >= threshold

    def _is_superseded_or_stopped_locked(self, gen: int) -> bool:
        return self._stopped or self._generation != gen

    def _recently_warmed_locked(self, path: Path, now: float) -> bool:
        ts = self._warmed_at.get(path)
        if ts is None:
            return False
        if (now - ts) < self._dedup_ttl_s:
            return True
        self._warmed_at.pop(path, None)
        return False

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                while self._pending_target is None and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    self._warming = False
                    self._active_target = None
                    self._active_source = None
                    self._active_model_id = None
                    self._active_label = None
                    self._cond.notify_all()
                    return
                target = self._pending_target
                source = self._pending_source
                model_id = self._pending_model_id
                label = self._pending_label or (target.label if target is not None else "")
                self._pending_target = None
                self._pending_model_id = None
                self._pending_label = None
                gen = self._generation
                self._active_target = target
                self._active_source = source
                self._active_model_id = model_id
                self._active_label = label
                self._active_gen = gen
                self._warming = True

            try:
                if target is not None:
                    self._warm_target(target, gen, source=source, label=label)
            except Exception as exc:
                logger.debug("Page Cache 预热异常（已安全忽略）：%s", exc)
                with self._lock:
                    if not self._is_superseded_or_stopped_locked(gen):
                        self._last_error = f"{type(exc).__name__}: {exc}"
                        self._message = f"预载异常：{exc}"
            finally:
                with self._lock:
                    self._warming = False
                    self._active_target = None
                    self._active_source = None
                    self._active_model_id = None
                    self._active_label = None
                    self._current_file = None
                    self._speed_mib_s = None
                    self._cond.notify_all()

    def _warm_mock_manual(self, gen: int, label: str) -> None:
        """MOCK 模式下的轻量模拟预载，便于前端与单测验证进度与取消。"""
        total = 4 * 1024 * 1024 * 1024
        with self._lock:
            self._files_total = 2
            self._files_done = 0
            self._bytes_total = total
            self._bytes_done = 0
            self._speed_mib_s = 512.0
            self._message = f"正在模拟预载 {label} 到内存…"
        for step in range(1, 5):
            with self._lock:
                if self._is_superseded_or_stopped_locked(gen):
                    if not self._stopped:
                        self._aborted_superseded += 1
                    return
                self._cond.wait(timeout=0.025)
                if self._is_superseded_or_stopped_locked(gen):
                    if not self._stopped:
                        self._aborted_superseded += 1
                    return
                self._bytes_done = (total * step) // 4
                self._files_done = 1 if step < 4 else 2
                self._current_file = "mock_dit.safetensors" if step < 4 else "mock_vae.safetensors"
        with self._lock:
            if not self._is_superseded_or_stopped_locked(gen):
                self._message = f"{label} 已模拟预载完成"

    def _warm_target(
        self,
        recipe: Recipe,
        gen: int,
        *,
        source: PrewarmSource,
        label: str,
    ) -> None:
        if self._mock and not self._enabled:
            self._warm_mock_manual(gen, label)
            return

        try:
            paths = list(self._resolve_paths_fn(recipe))
        except Exception as exc:
            logger.debug("解析预热权重路径失败：%s", exc)
            return

        # 将 HF blobs/ 下的 SHA256 文件名映射回可读的原始权重文件名
        friendly_names: dict[Path, str] = {}
        try:
            hub_mod: Any = importlib.import_module("huggingface_hub")
            for w in resolve_recipe_weights(recipe):
                cached = hub_mod.try_to_load_from_cache(w.repo, w.path, revision=w.revision)
                if isinstance(cached, str):
                    friendly_names[Path(cached).resolve()] = Path(w.path).name
        except Exception:
            pass

        valid_entries: list[tuple[Path, int, str]] = []
        for raw_path in paths:
            try:
                resolved = raw_path.resolve()
                if resolved.is_file():
                    display_name = friendly_names.get(resolved, raw_path.name)
                    valid_entries.append((resolved, resolved.stat().st_size, display_name))
            except OSError:
                continue

        # 手动页缓存预载采用 DiT 优先窗口预算（默认 21 GiB 贴合 Colab L4 有效页缓存窗口）：
        # 先读轻量适配器/小文件，最后读 19.5 GiB 核心 DiT，防止后续大文件将 DiT 顶出 LRU。
        dit_focused = False
        if source == "manual" and valid_entries:
            valid_entries, dit_focused = self._prioritize_manual_entries(valid_entries)

        total_bytes = sum(sz for _, sz, _ in valid_entries)
        with self._lock:
            if self._is_superseded_or_stopped_locked(gen):
                if not self._stopped:
                    self._aborted_superseded += 1
                return
            self._files_total = len(valid_entries)
            self._files_done = 0
            self._bytes_total = total_bytes
            self._bytes_done = 0
            if source == "manual":
                scope_hint = "核心 DiT 主干" if dit_focused else "全部权重"
                self._message = f"正在后台预载 {label}（{scope_hint}）到内存…"

        # 手动预载前先用 POSIX_FADV_DONTNEED 腾出其他非共享旧模型的过期页缓存，
        # 避免 Linux 2-list LRU 在低 free RAM 下优先淘汰刚单次顺序读入的新模型页（自驱逐）。
        if source == "manual" and valid_entries:
            target_paths = {resolved for resolved, _, _ in valid_entries}
            needed_bytes = 0
            for resolved, fsize, _ in valid_entries:
                ratio = self._sample_file_ratio_fn(resolved)
                if ratio is None or ratio < DEFAULT_MANUAL_SKIP_HOT_RATIO:
                    needed_bytes += fsize
            try:
                cur_free = int(self._available_ram_fn())
            except Exception:
                cur_free = 0
            if needed_bytes > 0 and cur_free < (needed_bytes + 2 * 2**30):
                evicted_bytes = self._evict_other_models_page_cache(target_paths)
                if evicted_bytes > 0:
                    self.invalidate_hotness_cache()
                    logger.info(
                        "手动预载 %s 前已释放旧模型过期页缓存 %.2f GiB（POSIX_FADV_DONTNEED）",
                        label,
                        evicted_bytes / 2**30,
                    )

        t0 = self._clock()
        warmed_files = 0
        warmed_bytes = 0
        skipped_hot = 0
        guard_gib = (
            self._manual_min_available_ram_bytes if source == "manual" else self._min_free_ram_bytes
        ) / 2**30
        guard_name = "可用内存" if source == "manual" else "纯空闲内存"

        for resolved, fsize, display_name in valid_entries:
            with self._lock:
                if self._is_superseded_or_stopped_locked(gen):
                    if not self._stopped:
                        self._aborted_superseded += 1
                    return
                self._current_file = display_name

            # 手动预载时跳过已在 Page Cache >= 90% 的热文件（如共享 32B 文本编码器），避免无谓读盘
            if source == "manual":
                ratio = self._sample_file_ratio_fn(resolved)
                if ratio is not None and ratio >= DEFAULT_MANUAL_SKIP_HOT_RATIO:
                    skipped_hot += 1
                    with self._lock:
                        self._bytes_done = min(total_bytes, self._bytes_done + fsize)
                        self._files_done += 1
                    continue

            if not self._has_ram_headroom(source):
                with self._lock:
                    self._aborted_ram += 1
                    if source == "manual":
                        self._message = (
                            f"预载 {label} 已暂停：{guard_name}低于 {guard_gib:.0f} GiB 安全底线"
                        )
                logger.info(
                    "Page Cache 预热已跳过/停止（%s，source=%s）：%s低于 %.1f GiB 护栏",
                    label,
                    source,
                    guard_name,
                    guard_gib,
                )
                return

            before_bytes = self._bytes_read
            ok = self._warm_file(
                resolved,
                gen,
                source=source,
                label=label,
                t0=t0,
                warmed_bytes_before=warmed_bytes,
                guard_gib=guard_gib,
                guard_name=guard_name,
            )
            delta = max(0, self._bytes_read - before_bytes)
            warmed_bytes += delta
            if not ok:
                return
            warmed_files += 1
            with self._lock:
                self._files_done += 1
            self.invalidate_hotness_cache()

        elapsed = max(0.001, self._clock() - t0)
        with self._lock:
            if not self._is_superseded_or_stopped_locked(gen) and source == "manual":
                scope_hint = "核心 DiT" if dit_focused else "权重"
                if warmed_bytes > 0:
                    self._message = (
                        f"{label} {scope_hint}已载入内存（补读 {warmed_bytes / 2**30:.2f} GiB，"
                        f"耗时 {elapsed:.1f}s）"
                    )
                elif skipped_hot > 0:
                    self._message = f"{label} {scope_hint}已全部在内存中，无需重复读盘"
                else:
                    self._message = f"{label} 内存预载已完成"
        if warmed_bytes > 0:
            logger.info(
                "Page Cache 预热完成（%s，source=%s）：%d 个文件，%.2f GiB，耗时 %.2fs",
                label,
                source,
                warmed_files,
                warmed_bytes / 2**30,
                elapsed,
            )

    @staticmethod
    def _is_dit_weight_name(name: str) -> bool:
        low = name.lower()
        if "qwen3vl" in low or "text_encoder" in low or "vae" in low:
            return False
        return any(
            token in low
            for token in (
                "fl2va",
                "ref2va",
                "image_pruned",
                "h3_image",
                "h3-image",
                "ideogram",
                "singularity",
                "viggle",
                "relayvsr_x2",
                "dit",
            )
        )

    def _prioritize_manual_entries(
        self,
        entries: list[tuple[Path, int, str]],
    ) -> tuple[list[tuple[Path, int, str]], bool]:
        """按 Colab ~21 GiB 有效页缓存窗口裁剪并排序：小文件先读、核心 DiT 最后读。"""
        dit_items = [item for item in entries if self._is_dit_weight_name(item[2])]
        other_items = [item for item in entries if not self._is_dit_weight_name(item[2])]
        budget = self._manual_cache_budget_bytes
        total = sum(sz for _, sz, _ in entries)
        if budget <= 0 or total <= budget or not dit_items:
            # 整包在窗口内：非 DiT 先读、DiT 放最后（保住最慢主干在 LRU 头部）
            ordered = sorted(other_items, key=lambda x: x[1]) + sorted(
                dit_items, key=lambda x: x[1]
            )
            return ordered, False

        # 整包超过窗口（如 39 GiB π-H3）：优先保住全部核心 DiT，余量塞入轻量适配器/小 VAE
        selected_dit = sorted(dit_items, key=lambda x: x[1])
        used = sum(sz for _, sz, _ in selected_dit)
        selected_other: list[tuple[Path, int, str]] = []
        for item in sorted(other_items, key=lambda x: x[1]):
            if used + item[1] <= budget:
                selected_other.append(item)
                used += item[1]
        return selected_other + selected_dit, True

    def _evict_other_models_page_cache(self, keep_paths: set[Path]) -> int:
        """在 Linux 上用 POSIX_FADV_DONTNEED 释放非目标模型的旧页缓存，防止手动预载自驱逐。"""
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        if not callable(fadvise) or dontneed is None:
            return 0
        try:
            from h3_combo.benchmark_recipes import (
                FAST_TELA,
                IDEOGRAM_DEFAULT,
                IMAGE_INT4_QUALITY,
                IMAGE_QUALITY,
                QUALITY_INT4_TELA,
                QUALITY_RELAY_TELA,
                QUALITY_TELA,
                REF2VA_DEFAULT,
                REF2VA_FAST,
                REF2VA_SINGULARITY_V3,
                VIGGLE_EDIT_DEFAULT,
                VIGGLE_SWAP_DEFAULT,
            )

            all_recipes: tuple[Recipe, ...] = (
                IMAGE_QUALITY,
                IMAGE_INT4_QUALITY,
                IDEOGRAM_DEFAULT,
                QUALITY_TELA,
                QUALITY_INT4_TELA,
                QUALITY_RELAY_TELA,
                FAST_TELA,
                REF2VA_DEFAULT,
                REF2VA_SINGULARITY_V3,
                REF2VA_FAST,
                VIGGLE_SWAP_DEFAULT,
                VIGGLE_EDIT_DEFAULT,
            )
        except Exception:
            return 0

        candidates: set[Path] = set()
        for r in all_recipes:
            try:
                for p in self._resolve_paths_fn(r):
                    resolved = p.resolve()
                    if resolved not in keep_paths and resolved.is_file():
                        candidates.add(resolved)
            except Exception:
                continue

        evicted_bytes = 0
        for path in candidates:
            try:
                fsize = path.stat().st_size
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                fadvise(fd, 0, 0, dontneed)
                evicted_bytes += fsize
            except OSError:
                pass
            finally:
                os.close(fd)
        return evicted_bytes

    def _warm_file(
        self,
        resolved: Path,
        gen: int,
        *,
        source: PrewarmSource,
        label: str,
        t0: float,
        warmed_bytes_before: int,
        guard_gib: float,
        guard_name: str,
    ) -> bool:
        now = self._clock()
        with self._lock:
            if self._is_superseded_or_stopped_locked(gen):
                if not self._stopped:
                    self._aborted_superseded += 1
                return False
            if source == "auto" and self._recently_warmed_locked(resolved, now):
                return True

        fadvise = getattr(os, "posix_fadvise", None)
        willneed = getattr(os, "POSIX_FADV_WILLNEED", None)
        file_read = 0

        try:
            with resolved.open("rb") as fh:
                if callable(fadvise) and willneed is not None:
                    with contextlib.suppress(OSError):
                        fadvise(fh.fileno(), 0, 0, willneed)

                while True:
                    with self._lock:
                        if self._is_superseded_or_stopped_locked(gen):
                            if not self._stopped:
                                self._aborted_superseded += 1
                            return False
                        busy_fn = self._is_gpu_busy_fn
                    if not self._has_ram_headroom(source):
                        with self._lock:
                            self._aborted_ram += 1
                            if source == "manual":
                                self._message = (
                                    f"预载 {label} 已暂停：{guard_name}低于 "
                                    f"{guard_gib:.0f} GiB 护栏"
                                )
                        return False

                    gpu_busy = False
                    if busy_fn is not None:
                        with contextlib.suppress(Exception):
                            gpu_busy = bool(busy_fn())

                    if source == "manual":
                        eff_chunk = (
                            min(self._chunk_bytes, DEFAULT_BUSY_CHUNK_BYTES)
                            if gpu_busy
                            else self._chunk_bytes
                        )
                        eff_sleep = (
                            max(self._chunk_sleep_s, DEFAULT_BUSY_CHUNK_SLEEP_S)
                            if gpu_busy
                            else min(self._chunk_sleep_s, DEFAULT_IDLE_MANUAL_SLEEP_S)
                        )
                    else:
                        eff_chunk = self._chunk_bytes
                        eff_sleep = self._chunk_sleep_s

                    chunk = fh.read(eff_chunk)
                    if not chunk:
                        break
                    clen = len(chunk)
                    file_read += clen
                    elapsed = max(0.05, self._clock() - t0)
                    speed = (warmed_bytes_before + file_read) / (1024 * 1024) / elapsed
                    with self._lock:
                        self._bytes_read += clen
                        self._bytes_done = min(
                            max(self._bytes_total, self._bytes_done + clen),
                            self._bytes_done + clen,
                        )
                        self._speed_mib_s = speed
                        if eff_sleep > 0.0:
                            if self._is_superseded_or_stopped_locked(gen):
                                if not self._stopped:
                                    self._aborted_superseded += 1
                                return False
                            self._cond.wait(timeout=eff_sleep)
        except OSError as exc:
            logger.debug("读取预热权重文件失败（%s）：%s", resolved.name, exc)
            return True

        with self._lock:
            if self._is_superseded_or_stopped_locked(gen):
                if not self._stopped:
                    self._aborted_superseded += 1
                return False
            self._warmed_at[resolved] = self._clock()
            self._files_warmed += 1
        return True
