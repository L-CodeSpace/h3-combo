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
from typing import Any

import psutil

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe
from h3_combo.tela_assets import Weight

logger = logging.getLogger(__name__)

Recipe = ImageRecipe | VideoRecipe

DEFAULT_MIN_FREE_RAM_BYTES: int = 12 * 2**30
DEFAULT_CHUNK_BYTES: int = 8 * 1024 * 1024
DEFAULT_CHUNK_SLEEP_S: float = 0.005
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
    """返回真正未占用（不含可回收 Page Cache）的空闲物理内存，避免预热驱逐当前任务缓存。"""
    vm = psutil.virtual_memory()
    return int(getattr(vm, "free", vm.available))


class WeightPageCachePrewarmer:
    """单后台守护线程的 Linux Page Cache 权重预热器。

    特性：
    - 仅在真实 Linux CUDA 环境（`os.name == "posix"` 且 `not mock`）默认启用；
      Windows 或 mock 模式下为安全 no-op（测试可通过 `enabled=True` 显式开启）。
    - 预热每个文件前及分块读取期间持续校验可用物理内存 >= 15 GiB，
      若内存吃紧、出现更新的预热目标或收到停止信号则立即中断。
    - 优先调用 `os.posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED)` 并配合 8 MiB
      低优先级限速顺序读入 Page Cache，避免抢占正在进行的 GPU 推理 I/O。
    - 对 120 秒内已预热过的路径自动去重跳过。
    """

    def __init__(
        self,
        *,
        mock: bool = False,
        enabled: bool | None = None,
        min_free_ram_bytes: int = DEFAULT_MIN_FREE_RAM_BYTES,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        chunk_sleep_s: float = DEFAULT_CHUNK_SLEEP_S,
        dedup_ttl_s: float = DEFAULT_DEDUP_TTL_S,
        resolve_paths_fn: Callable[[Recipe], Sequence[Path]] | None = None,
        available_ram_fn: Callable[[], int] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._enabled = (os.name == "posix" and not mock) if enabled is None else bool(enabled)
        self._min_free_ram_bytes = max(0, int(min_free_ram_bytes))
        self._chunk_bytes = max(4096, int(chunk_bytes))
        self._chunk_sleep_s = max(0.0, float(chunk_sleep_s))
        self._dedup_ttl_s = max(0.0, float(dedup_ttl_s))
        self._resolve_paths_fn = resolve_paths_fn or resolve_cached_weight_paths
        self._available_ram_fn = available_ram_fn or _default_available_ram_bytes
        self._clock = clock_fn or time.monotonic

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stopped = False
        self._worker: threading.Thread | None = None

        self._generation = 0
        self._pending_target: Recipe | None = None
        self._active_target: Recipe | None = None
        self._warming = False

        self._warmed_at: dict[Path, float] = {}
        self._hotness_cache: dict[str, tuple[float, float]] = {}
        self._files_warmed = 0
        self._bytes_read = 0
        self._aborted_ram = 0
        self._aborted_superseded = 0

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

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "warming": self._warming,
                "active_target": self._active_target.label if self._active_target else None,
                "files_warmed": self._files_warmed,
                "bytes_read": self._bytes_read,
                "aborted_ram": self._aborted_ram,
                "aborted_superseded": self._aborted_superseded,
                "dedup_entries": len(self._warmed_at),
            }

    def schedule(self, recipe: Recipe) -> bool:
        """提交下一模型预热目标；较新目标会自动抢占并取消尚未完成的旧预热。"""
        if not self._enabled:
            return False
        with self._lock:
            if self._stopped:
                return False
            if self._warming and self._active_target == recipe and self._pending_target is None:
                return True
            if self._pending_target == recipe:
                return True
            self._generation += 1
            self._pending_target = recipe
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="h3-pagecache-prewarmer",
                    daemon=True,
                )
                self._worker.start()
            self._cond.notify_all()
            return True

    def cancel(self) -> None:
        """立即取消当前及待执行的预热任务（保持线程可继续接收后续任务）。"""
        with self._lock:
            self._generation += 1
            self._pending_target = None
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

    def _has_ram_headroom(self) -> bool:
        try:
            avail = int(self._available_ram_fn())
        except Exception:
            return False
        return avail >= self._min_free_ram_bytes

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
                    self._cond.notify_all()
                    return
                target = self._pending_target
                self._pending_target = None
                gen = self._generation
                self._active_target = target
                self._warming = True

            try:
                if target is not None:
                    self._warm_target(target, gen)
            except Exception as exc:
                logger.debug("Page Cache 预热异常（已安全忽略）：%s", exc)
            finally:
                with self._lock:
                    self._warming = False
                    self._active_target = None
                    self._cond.notify_all()

    def _warm_target(self, recipe: Recipe, gen: int) -> None:
        try:
            paths = list(self._resolve_paths_fn(recipe))
        except Exception as exc:
            logger.debug("解析预热权重路径失败：%s", exc)
            return

        t0 = self._clock()
        warmed_files = 0
        warmed_bytes = 0
        for raw_path in paths:
            with self._lock:
                if self._is_superseded_or_stopped_locked(gen):
                    if not self._stopped:
                        self._aborted_superseded += 1
                    return
            if not self._has_ram_headroom():
                with self._lock:
                    self._aborted_ram += 1
                logger.info(
                    "Page Cache 预热已跳过/停止（%s）：纯空闲内存低于 %.1f GiB 护栏",
                    recipe.label,
                    self._min_free_ram_bytes / 2**30,
                )
                return
            before_bytes = self._bytes_read
            ok = self._warm_file(raw_path, gen)
            warmed_bytes += max(0, self._bytes_read - before_bytes)
            if not ok:
                return
            warmed_files += 1
        if warmed_bytes > 0:
            logger.info(
                "Page Cache 预热完成（%s）：%d 个文件，%.2f GiB，耗时 %.2fs",
                recipe.label,
                warmed_files,
                warmed_bytes / 2**30,
                max(0.0, self._clock() - t0),
            )

    def _warm_file(self, raw_path: Path, gen: int) -> bool:
        try:
            resolved = raw_path.resolve()
        except OSError:
            return True
        if not resolved.is_file():
            return True

        now = self._clock()
        with self._lock:
            if self._is_superseded_or_stopped_locked(gen):
                if not self._stopped:
                    self._aborted_superseded += 1
                return False
            if self._recently_warmed_locked(resolved, now):
                return True

        fadvise = getattr(os, "posix_fadvise", None)
        willneed = getattr(os, "POSIX_FADV_WILLNEED", None)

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
                    if not self._has_ram_headroom():
                        with self._lock:
                            self._aborted_ram += 1
                        return False

                    chunk = fh.read(self._chunk_bytes)
                    if not chunk:
                        break
                    with self._lock:
                        self._bytes_read += len(chunk)
                        if self._chunk_sleep_s > 0.0:
                            if self._is_superseded_or_stopped_locked(gen):
                                if not self._stopped:
                                    self._aborted_superseded += 1
                                return False
                            self._cond.wait(timeout=self._chunk_sleep_s)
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
