from __future__ import annotations

import fnmatch
import importlib
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from h3_combo.catalog import ComponentId, StorageTier
from h3_combo.scheduler.activity import ActivityPhase, ServerActivityTracker

logger = logging.getLogger(__name__)

_TQDM_LOCK = threading.RLock()


def make_hf_tqdm_class(
    *,
    activity: ServerActivityTracker,
    component_id: ComponentId,
    component_name: str,
    target_tier: StorageTier,
    min_interval_s: float = 0.25,
) -> type[Any]:
    """构造兼容 huggingface_hub（含 HTTP / hf_transfer / hf_xet）的 tqdm 进度回调类。

    补齐 RLock、reset、set_postfix 等完整接口，防止新版 huggingface_hub/hf_xet
    在回调期间因缺失方法或空锁静默停更。
    """

    class _ActivityTqdm:
        def __init__(
            self,
            iterable: Any = None,
            *args: Any,
            desc: str | None = None,
            total: float | None = None,
            initial: float = 0.0,
            unit: str = "B",
            disable: bool = False,
            **kwargs: Any,
        ) -> None:
            del args, kwargs
            self._iterable = iterable
            self.desc = str(desc or "").strip()
            self.total = float(total) if total is not None else 0.0
            self.n = float(initial or 0.0)
            self.unit = str(unit or "B")
            self.disable = bool(disable)
            self._start_ts = time.monotonic()
            self._last_emit = 0.0
            if not self.disable and self.total > 0 and self.unit == "B":
                self._emit(force=True)

        def __iter__(self) -> Any:
            if self._iterable is None:
                return iter(())
            for item in self._iterable:
                yield item
                self.update(1)

        def __enter__(self) -> _ActivityTqdm:
            return self

        def __exit__(self, *exc_info: Any) -> None:
            self.close()

        def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
            if desc is not None:
                self.desc = str(desc).strip()
            if refresh:
                self.refresh()

        def set_description_str(self, desc: str | None = None, refresh: bool = True) -> None:
            self.set_description(desc, refresh=refresh)

        def set_postfix(
            self,
            ordered_dict: Any = None,
            refresh: bool = True,
            **kwargs: Any,
        ) -> None:
            del ordered_dict, kwargs
            if refresh:
                self.refresh()

        def set_postfix_str(self, s: str = "", refresh: bool = True) -> None:
            del s
            if refresh:
                self.refresh()

        def reset(self, total: float | None = None) -> None:
            self.n = 0.0
            if total is not None:
                self.total = float(total)
            self._start_ts = time.monotonic()
            self._last_emit = 0.0

        def clear(self, nolock: bool = False) -> None:
            del nolock

        @classmethod
        def write(cls, s: str, file: Any = None, end: str = "\n", nolock: bool = False) -> None:
            del file, end, nolock
            cleaned = s.strip()
            if cleaned:
                logger.info("[HF] %s", cleaned)

        def update(self, n: float = 1.0) -> None:
            self.n += float(n)
            if not self.disable and self.total > 0 and self.unit == "B":
                self._emit(force=self.n >= self.total)

        def refresh(self) -> None:
            if not self.disable and self.total > 0 and self.unit == "B":
                self._emit(force=False)

        def close(self) -> None:
            if not self.disable and self.total > 0 and self.unit == "B":
                self._emit(force=True)

        @staticmethod
        def get_lock() -> threading.RLock:
            return _TQDM_LOCK

        @staticmethod
        def set_lock(lock: Any) -> None:
            del lock

        def _emit(self, *, force: bool) -> None:
            now = time.monotonic()
            if not force and (now - self._last_emit) < min_interval_s:
                return
            self._last_emit = now

            elapsed = max(now - self._start_ts, 0.001)
            progress = min(max(self.n / self.total, 0.0), 1.0) if self.total > 0 else 0.0
            dl_gb = self.n / (1024**3)
            tot_gb = self.total / (1024**3)
            speed_mb_s = (self.n / (1024**2)) / elapsed
            remain_bytes = max(self.total - self.n, 0.0)
            eta_s = (remain_bytes / (1024**2)) / speed_mb_s if speed_mb_s > 0.05 else None
            fname = self.desc or "weights.safetensors"
            pct = progress * 100.0

            activity.update_loader(
                phase=ActivityPhase.DOWNLOADING,
                component_id=component_id,
                component_name=component_name,
                filename=fname,
                progress=progress,
                downloaded_gb=dl_gb,
                total_gb=tot_gb,
                speed_mb_s=speed_mb_s,
                eta_seconds=eta_s,
                target_tier=target_tier,
                message=(
                    f"正在下载 {component_name}（{fname} · {pct:.1f}% · "
                    f"{dl_gb:.2f}/{tot_gb:.2f} GB · {speed_mb_s:.1f} MB/s）"
                ),
            )

    return _ActivityTqdm


def _scan_dir_bytes(root: Path) -> int:
    """快速统计缓存目录下已落盘文件（含 .incomplete 临时分片）的总字节数。"""
    if not root.exists():
        return 0
    total = 0
    try:
        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in filenames:
                fpath = Path(dirpath) / fname
                try:
                    if not fpath.is_symlink():
                        total += fpath.stat().st_size
                except OSError:
                    continue
    except OSError:
        return total
    return total


def _repo_cache_dir(cache_dir: Path, repo_id: str) -> Path:
    hub_dir = cache_dir / f"models--{repo_id.replace('/', '--')}"
    if hub_dir.exists():
        return hub_dir
    alt_dir = cache_dir / "hub" / f"models--{repo_id.replace('/', '--')}"
    if alt_dir.exists():
        return alt_dir
    return cache_dir


ProgressEmitFn = Callable[[float, float, float, float | None, float | None, str], None]


def download_hf_component_with_progress(
    *,
    repo_id: str,
    subfolder: str | None,
    cache_dir: Path,
    token: str | None,
    component_id: ComponentId,
    component_name: str,
    target_tier: StorageTier,
    estimated_total_gb: float,
    weight_file: str | None = None,
    activity: ServerActivityTracker | None = None,
    on_progress: ProgressEmitFn | None = None,
    stop_event: threading.Event | None = None,
) -> Path | None:
    """参考 Wan2GP 的可靠逐文件下载策略：禁用易卡死的 Xet + 逐文件拉取 + 真实磁盘增量监控。

    1. 默认设置 HF_HUB_DISABLE_XET=1 规避 hf-xet 在 `Reconstructing (incomplete total...)` 挂起；
    2. 若提供 `weight_file`（如 Unsloth 预量化单文件 `.safetensors`），
       仅精确拉取该单文件并返回本地路径，绝不下载同仓库内的其他精度冗余文件；
    3. 否则通过 HfApi.repo_info 获取子目录精确文件清单与字节总量，逐文件调用 hf_hub_download，
       保证每个分片独立续传、详细日志落盘、不因多协程并发卡死；
    4. 并发运行 1 秒级磁盘字节监控线程，即使底层使用 hf_transfer/Rust 下载也能实时平滑
       汇报真实已下载 GB、网速（MB/s）与剩余耗时。
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    hf_hub = importlib.import_module("huggingface_hub")

    def _emit(
        frac: float,
        dl_gb: float,
        tot_gb: float,
        speed_mb_s: float | None,
        eta_s: float | None,
        fname: str,
    ) -> None:
        clamped = min(max(frac, 0.0), 1.0)
        if on_progress is not None:
            on_progress(clamped, dl_gb, tot_gb, speed_mb_s, eta_s, fname)
        elif activity is not None:
            pct = clamped * 100.0
            spd_txt = f" · {speed_mb_s:.1f} MB/s" if speed_mb_s is not None else ""
            activity.update_loader(
                phase=ActivityPhase.DOWNLOADING,
                component_id=component_id,
                component_name=component_name,
                filename=fname,
                progress=clamped,
                downloaded_gb=dl_gb,
                total_gb=tot_gb,
                speed_mb_s=speed_mb_s,
                eta_seconds=eta_s,
                target_tier=target_tier,
                message=(
                    f"正在下载 {component_name}（{fname} · {pct:.1f}% · "
                    f"{dl_gb:.2f}/{tot_gb:.2f} GB{spd_txt}）"
                ),
            )

    # 精确单文件模式（Unsloth 预量化 INT8/FP8 单文件或用户覆写单文件）
    if weight_file:
        clean_file = weight_file.lstrip("/")
        exact_bytes = 0
        try:
            api = hf_hub.HfApi(token=token)
            info = api.repo_info(repo_id=repo_id, files_metadata=True)
            for sibling in getattr(info, "siblings", None) or ():
                if str(getattr(sibling, "rfilename", "") or "") == clean_file:
                    exact_bytes = max(int(getattr(sibling, "size", 0) or 0), 0)
                    break
        except Exception as exc:
            logger.debug("单文件元数据探测跳过（%s/%s）：%s", repo_id, clean_file, exc)

        target_bytes = (
            exact_bytes if exact_bytes > 0 else max(int(estimated_total_gb * (1024**3)), 1)
        )
        total_gb = target_bytes / (1024**3)
        short_name = f"[1/1] {Path(clean_file).name}"
        logger.info(
            "开始精确单文件下载 %s（仓库=%s，文件=%s，总计 %.2f GB，XET已禁用=%s）",
            component_name,
            repo_id,
            clean_file,
            total_gb,
            os.environ.get("HF_HUB_DISABLE_XET", "0"),
        )
        if stop_event is not None and stop_event.is_set():
            return None

        watch_stop = threading.Event()
        repo_root = _repo_cache_dir(cache_dir, repo_id)
        before_bytes = _scan_dir_bytes(repo_root)
        file_start = time.monotonic()

        def _watch_single() -> None:
            while not watch_stop.wait(1.0):
                now_bytes = _scan_dir_bytes(_repo_cache_dir(cache_dir, repo_id))
                delta = min(max(now_bytes - before_bytes, 0), target_bytes)
                elapsed_f = max(time.monotonic() - file_start, 0.1)
                spd_mb = (delta / (1024**2)) / elapsed_f
                frac = min(delta / target_bytes, 0.995)
                rem_mb = max(target_bytes - delta, 0) / (1024**2)
                eta_s = rem_mb / spd_mb if spd_mb > 0.1 else None
                _emit(frac, delta / (1024**3), total_gb, spd_mb, eta_s, short_name)

        _emit(0.0, 0.0, total_gb, None, None, short_name)
        watcher = threading.Thread(target=_watch_single, daemon=True)
        watcher.start()
        try:
            local_file = hf_hub.hf_hub_download(
                repo_id=repo_id,
                filename=clean_file,
                cache_dir=str(cache_dir),
                token=token,
            )
        finally:
            watch_stop.set()
            watcher.join(timeout=1.5)

        elapsed_f = max(time.monotonic() - file_start, 0.1)
        spd_f = (target_bytes / (1024**2)) / elapsed_f
        logger.info("单文件完成 %s（耗时 %.1fs，均速 %.1f MB/s）", short_name, elapsed_f, spd_f)
        _emit(1.0, total_gb, total_gb, spd_f, 0.0, short_name)
        return Path(local_file)

    # 尝试枚举目标子目录内的精确文件列表与真实字节大小（Wan2GP 逐文件下载模式）
    file_entries: list[tuple[str, int]] = []
    try:
        api = hf_hub.HfApi(token=token)
        info = api.repo_info(repo_id=repo_id, files_metadata=True)
        pattern = f"{subfolder.rstrip('/')}/*" if subfolder else "*"
        for sibling in getattr(info, "siblings", None) or ():
            rfilename = str(getattr(sibling, "rfilename", "") or "")
            if not rfilename:
                continue
            if subfolder and not (
                rfilename.startswith(f"{subfolder.rstrip('/')}/")
                or fnmatch.fnmatch(rfilename, pattern)
            ):
                continue
            fsize = int(getattr(sibling, "size", 0) or 0)
            file_entries.append((rfilename, max(fsize, 0)))
    except Exception as exc:
        logger.warning("获取仓库 %s 文件清单失败（%s），回退 snapshot_download。", repo_id, exc)

    if not file_entries:
        # 回退通道：受控并发 snapshot_download + 磁盘增量监控
        watch_stop = threading.Event()
        baseline_bytes = _scan_dir_bytes(_repo_cache_dir(cache_dir, repo_id))
        target_bytes = max(int(estimated_total_gb * (1024**3)), 1)
        t0 = time.monotonic()

        def _watch_fallback() -> None:
            while not watch_stop.wait(1.0):
                cur = _scan_dir_bytes(_repo_cache_dir(cache_dir, repo_id))
                delta = max(cur - baseline_bytes, 0)
                elapsed = max(time.monotonic() - t0, 0.1)
                spd = (delta / (1024**2)) / elapsed
                frac = min(delta / target_bytes, 0.99)
                rem_mb = max(target_bytes - delta, 0) / (1024**2)
                eta = rem_mb / spd if spd > 0.1 else None
                _emit(
                    frac,
                    delta / (1024**3),
                    estimated_total_gb,
                    spd,
                    eta,
                    subfolder or repo_id,
                )

        watcher = threading.Thread(target=_watch_fallback, daemon=True)
        watcher.start()
        try:
            allow_patterns = [f"{subfolder}/*"] if subfolder else None
            tqdm_cls = (
                make_hf_tqdm_class(
                    activity=activity,
                    component_id=component_id,
                    component_name=component_name,
                    target_tier=target_tier,
                )
                if activity is not None and on_progress is None
                else None
            )
            dl_kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "allow_patterns": allow_patterns,
                "cache_dir": str(cache_dir),
                "token": token,
                "max_workers": 2,
            }
            if tqdm_cls is not None:
                dl_kwargs["tqdm_class"] = tqdm_cls
            hf_hub.snapshot_download(**dl_kwargs)
        finally:
            watch_stop.set()
            watcher.join(timeout=1.5)
        return None

    total_bytes = sum(sz for _, sz in file_entries)
    total_gb = (total_bytes / (1024**3)) if total_bytes > 0 else max(estimated_total_gb, 0.1)
    logger.info(
        "开始逐文件下载 %s（仓库=%s，共 %d 个文件，总计 %.2f GB，XET已禁用=%s）",
        component_name,
        repo_id,
        len(file_entries),
        total_gb,
        os.environ.get("HF_HUB_DISABLE_XET", "0"),
    )

    completed_bytes = 0
    started_all = time.monotonic()

    for idx, (rfilename, fsize) in enumerate(file_entries, start=1):
        if stop_event is not None and stop_event.is_set():
            return None
        short_name = f"[{idx}/{len(file_entries)}] {Path(rfilename).name}"
        file_gb = fsize / (1024**3)
        logger.info("下载分片 %s（%.2f GB）...", short_name, file_gb)

        # 启动实时磁盘字节监控：无论 hf_transfer 还是普通 HTTP，每秒平滑更新真实网速与进度
        watch_stop = threading.Event()
        repo_root = _repo_cache_dir(cache_dir, repo_id)
        before_bytes = _scan_dir_bytes(repo_root)
        file_start = time.monotonic()

        def _watch_file(
            _short: str = short_name,
            _fsize: int = fsize,
            _base_done: int = completed_bytes,
            _before: int = before_bytes,
            _fstart: float = file_start,
            _stop: threading.Event = watch_stop,
            _idx: int = idx,
        ) -> None:
            while not _stop.wait(1.0):
                now_bytes = _scan_dir_bytes(_repo_cache_dir(cache_dir, repo_id))
                delta = max(now_bytes - _before, 0)
                if _fsize > 0:
                    delta = min(delta, _fsize)
                cur_done = _base_done + delta
                elapsed_f = max(time.monotonic() - _fstart, 0.1)
                spd_mb = (delta / (1024**2)) / elapsed_f
                if spd_mb < 0.05:
                    elapsed_all = max(time.monotonic() - started_all, 0.1)
                    spd_mb = (cur_done / (1024**2)) / elapsed_all
                frac = (
                    min(cur_done / total_bytes, 0.995)
                    if total_bytes > 0
                    else min((_idx - 1) / max(len(file_entries), 1), 0.99)
                )
                rem_mb = max(total_bytes - cur_done, 0) / (1024**2)
                eta_s = rem_mb / spd_mb if spd_mb > 0.1 else None
                _emit(frac, cur_done / (1024**3), total_gb, spd_mb, eta_s, _short)

        _emit(
            completed_bytes / total_bytes if total_bytes > 0 else 0.0,
            completed_bytes / (1024**3),
            total_gb,
            None,
            None,
            short_name,
        )
        watcher = threading.Thread(target=_watch_file, daemon=True)
        watcher.start()
        try:
            hf_hub.hf_hub_download(
                repo_id=repo_id,
                filename=rfilename,
                cache_dir=str(cache_dir),
                token=token,
            )
        finally:
            watch_stop.set()
            watcher.join(timeout=1.5)

        completed_bytes += fsize
        elapsed_f = max(time.monotonic() - file_start, 0.1)
        spd_f = (fsize / (1024**2)) / elapsed_f if fsize > 0 else 0.0
        logger.info("分片完成 %s（耗时 %.1fs，均速 %.1f MB/s）", short_name, elapsed_f, spd_f)
        frac_done = (
            min(completed_bytes / total_bytes, 1.0)
            if total_bytes > 0
            else idx / max(len(file_entries), 1)
        )
        rem_mb = max(total_bytes - completed_bytes, 0) / (1024**2)
        eta_done = rem_mb / spd_f if spd_f > 0.1 and rem_mb > 0 else 0.0
        _emit(frac_done, completed_bytes / (1024**3), total_gb, spd_f, eta_done, short_name)
    return None
