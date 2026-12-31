"""Linux mincore(2) 零 I/O 页缓存热度探测器与配方权重路径解析。"""

from __future__ import annotations

import ctypes
import importlib
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe, is_diffusers_image_model
from h3_combo.tela_assets import Weight

Recipe = ImageRecipe | VideoRecipe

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


def resolve_recipe_weights(recipe: Recipe) -> tuple[Weight, ...]:
    """解析配方运行所需的权重清单（去重并保持主干/编码器优先顺序）。"""
    if isinstance(recipe, ImageRecipe) and is_diffusers_image_model(recipe.model):
        return ()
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


class PageCacheHotnessProbe:
    """带 3 秒 TTL 缓存的零 I/O Linux Page Cache 热度探测器（供二阶亲和调度使用）。"""

    def __init__(
        self,
        *,
        ttl_s: float = DEFAULT_HOTNESS_CACHE_TTL_S,
        resolve_paths_fn: Callable[[Recipe], Sequence[Path]] | None = None,
        sample_file_ratio_fn: Callable[[Path], float | None] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._ttl_s = max(0.0, float(ttl_s))
        self._resolve_paths_fn = resolve_paths_fn or resolve_cached_weight_paths
        self._sample_file_ratio_fn = sample_file_ratio_fn or sample_file_page_cache_ratio
        self._clock = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, float]] = {}

    def get_hotness(self, recipe: Recipe) -> float | None:
        key = recipe.model_dump_json()
        now = self._clock()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and (now - cached[0]) < self._ttl_s:
                return cached[1]
        ratio = estimate_recipe_page_cache_hotness(
            recipe,
            resolve_paths_fn=self._resolve_paths_fn,
            sample_fn=self._sample_file_ratio_fn,
        )
        if ratio is not None:
            with self._lock:
                self._cache[key] = (self._clock(), ratio)
        return ratio

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()
