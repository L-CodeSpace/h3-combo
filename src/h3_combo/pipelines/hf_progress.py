from __future__ import annotations

import contextlib
import fnmatch
import importlib
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from h3_combo.catalog import ComponentId, StorageTier
from h3_combo.scheduler.activity import ActivityPhase, ServerActivityTracker

logger = logging.getLogger(__name__)

_TQDM_LOCK = threading.RLock()
_ETAG_LOCKS_GUARD = threading.Lock()
_ETAG_LOCKS: dict[str, threading.Lock] = {}
_ARIA2_MIN_FILE_BYTES = 16 * 1024 * 1024  # ≥16 MB 走多线程并发加速
_PARALLEL_CHUNK_BYTES = 16 * 1024 * 1024  # 每块 16 MB，单块独立重试防单流卡死
_FADVISE_STEP_BYTES = 512 * 1024 * 1024  # aria2c 写入每满 512 MiB 主动刷盘并释放页缓存
_DISK_RESERVE_BYTES = 3 * (1024**3)  # 下载前至少预留 3 GiB 安全磁盘空间


def _get_etag_lock(repo_id: str, etag: str) -> threading.Lock:
    """按 (repo_id, etag) 返回共享互斥锁，杜绝预下载与加载线程并发覆写同一 .incomplete。"""
    key = f"{repo_id}:{etag}"
    with _ETAG_LOCKS_GUARD:
        lock = _ETAG_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _ETAG_LOCKS[key] = lock
        return lock


def _drop_file_page_cache(
    path_or_fd: Path | int,
    offset: int = 0,
    length: int = 0,
    *,
    sync: bool = False,
) -> None:
    """在 Linux 上刷盘并释放页缓存（POSIX_FADV_DONTNEED），防止 53 GB 容器内存被下载撑爆。"""
    fadvise_fn: Any = getattr(os, "posix_fadvise", None)
    dontneed: Any = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise_fn is None or dontneed is None:
        return
    fdatasync_fn: Any = getattr(os, "fdatasync", None)
    if isinstance(path_or_fd, int):
        with contextlib.suppress(OSError):
            if sync and callable(fdatasync_fn):
                fdatasync_fn(path_or_fd)
            fadvise_fn(path_or_fd, offset, length, dontneed)
        return
    try:
        fd = os.open(str(path_or_fd), os.O_RDONLY)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            if sync and callable(fdatasync_fn):
                fdatasync_fn(fd)
            fadvise_fn(fd, offset, length, dontneed)
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


def _ensure_sufficient_disk_space(
    cache_dir: Path,
    required_bytes: int,
    *,
    label: str = "",
) -> None:
    """下载大文件前校验目标磁盘剩余空间（须 >= 待下体积 + 3 GiB），避免半途写满磁盘崩溃。"""
    if required_bytes < _ARIA2_MIN_FILE_BYTES:
        return
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(cache_dir)
    except OSError:
        return
    needed = required_bytes + _DISK_RESERVE_BYTES
    if usage.free < needed:
        free_gb = usage.free / (1024**3)
        req_gb = required_bytes / (1024**3)
        res_gb = _DISK_RESERVE_BYTES / (1024**3)
        msg = (
            f"磁盘剩余空间不足，无法下载 {label or '模型权重'}："
            f"当前可用 {free_gb:.1f} GB，至少需要 {req_gb + res_gb:.1f} GB"
            f"（文件 {req_gb:.1f} GB + 安全预留 {res_gb:.0f} GB）。请先清理旧缓存或产物后再试。"
        )
        raise RuntimeError(msg)


_ARIA2_PROGRESS_RE = re.compile(
    r"(\d+(?:\.\d+)?)(B|KiB|MiB|GiB|TiB)/(\d+(?:\.\d+)?)(B|KiB|MiB|GiB|TiB)"
    r"(?:\(\d+%\))?"
    r".*?DL:(\d+(?:\.\d+)?)(B|KiB|MiB|GiB|TiB)"
)
_UNIT_MULT: dict[str, float] = {
    "B": 1.0,
    "KiB": 1024.0,
    "MiB": 1024.0**2,
    "GiB": 1024.0**3,
    "TiB": 1024.0**4,
}


def _parse_aria2_progress(line: str) -> tuple[int, int, float] | None:
    """解析 aria2c 实时进度行，返回 (已下载字节, 总字节, 瞬时速度 MB/s)。"""
    m = _ARIA2_PROGRESS_RE.search(line)
    if not m:
        return None
    dl_bytes = int(float(m.group(1)) * _UNIT_MULT[m.group(2)])
    tot_bytes = int(float(m.group(3)) * _UNIT_MULT[m.group(4)])
    spd_bytes_s = float(m.group(5)) * _UNIT_MULT[m.group(6)]
    return dl_bytes, tot_bytes, spd_bytes_s / (1024.0**2)


def _link_or_copy_blob(blob_path: Path, snapshot_path: Path) -> None:
    """按 Hugging Face 标准缓存规范将 blobs/<etag> 链接至 snapshots/<commit>/<rfilename>。"""
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    if snapshot_path.exists() or snapshot_path.is_symlink():
        with contextlib.suppress(OSError):
            snapshot_path.unlink()
    rel_blob = os.path.relpath(blob_path, snapshot_path.parent)
    try:
        os.symlink(rel_blob, snapshot_path)
    except OSError:
        try:
            os.link(blob_path, snapshot_path)
        except OSError:
            shutil.copy2(blob_path, snapshot_path)


def _resolve_hf_blob_meta(
    hf_hub: Any,
    *,
    repo_id: str,
    rfilename: str,
    token: str | None,
    file_size_bytes: int,
    caller_label: str,
) -> tuple[str, str, str, int] | None:
    """拉取 HF Hub 文件元数据并规范化 `(etag, commit_hash, location, expected_size)`。"""
    try:
        hf_url = hf_hub.hf_hub_url(repo_id=repo_id, filename=rfilename)
        meta = hf_hub.get_hf_file_metadata(url=hf_url, token=token)
    except Exception as exc:
        logger.debug(
            "%s 获取 HF 文件元数据跳过（%s/%s）：%s",
            caller_label,
            repo_id,
            rfilename,
            exc,
        )
        return None

    etag = str(getattr(meta, "etag", "") or "").strip().strip('"')
    commit_hash = str(getattr(meta, "commit_hash", "") or "").strip()
    location = str(getattr(meta, "location", "") or "").strip()
    meta_size = int(getattr(meta, "size", 0) or 0)
    expected_size = meta_size if meta_size > 0 else file_size_bytes
    if not etag or not commit_hash or not location:
        return None
    return etag, commit_hash, location, expected_size


def _try_aria2c_download_into_hf_cache(
    *,
    hf_hub: Any,
    repo_id: str,
    rfilename: str,
    cache_dir: Path,
    token: str | None,
    short_name: str,
    file_size_bytes: int,
    base_completed_bytes: int,
    total_bytes: int,
    total_gb: float,
    emit: ProgressEmitFn,
    stop_event: threading.Event | None = None,
) -> Path | None:
    """检测到 aria2c 且文件 ≥16 MB 时，使用 16 并发连接高速拉取并原子落位到 HF 标准缓存。

    返回落位后的 snapshot 本地路径；若 aria2c 不可用或出错则返回 None 交由上层平滑回退。
    """
    aria2_bin = shutil.which("aria2c")
    if not aria2_bin or os.environ.get("H3_DISABLE_ARIA2", "0") == "1":
        return None
    if file_size_bytes > 0 and file_size_bytes < _ARIA2_MIN_FILE_BYTES:
        return None
    if not (hasattr(hf_hub, "hf_hub_url") and hasattr(hf_hub, "get_hf_file_metadata")):
        return None

    resolved = _resolve_hf_blob_meta(
        hf_hub,
        repo_id=repo_id,
        rfilename=rfilename,
        token=token,
        file_size_bytes=file_size_bytes,
        caller_label="aria2c",
    )
    if resolved is None:
        return None
    etag, commit_hash, location, expected_size = resolved
    if expected_size > 0 and expected_size < _ARIA2_MIN_FILE_BYTES:
        return None

    repo_folder = cache_dir / f"models--{repo_id.replace('/', '--')}"
    blobs_dir = repo_folder / "blobs"
    refs_dir = repo_folder / "refs"
    blob_path = blobs_dir / etag
    snapshot_path = repo_folder / "snapshots" / commit_hash / rfilename

    with _get_etag_lock(repo_id, etag):
        # 1. 缓存已存在且大小一致：0 秒直接命中，顺带补齐 refs/snapshots
        if blob_path.is_file() and (
            expected_size <= 0 or blob_path.stat().st_size == expected_size
        ):
            refs_dir.mkdir(parents=True, exist_ok=True)
            (refs_dir / "main").write_text(commit_hash, encoding="utf-8")
            if not snapshot_path.exists():
                _link_or_copy_blob(blob_path, snapshot_path)
            logger.info("命中本地缓存（跳过下载）：%s", short_name)
            return snapshot_path

        _ensure_sufficient_disk_space(cache_dir, expected_size, label=short_name)

        blobs_dir.mkdir(parents=True, exist_ok=True)
        incomplete_path = blobs_dir / f"{etag}.incomplete"
        connections = os.environ.get("H3_ARIA2_CONNECTIONS", "16").strip() or "16"

        cmd = [
            aria2_bin,
            "-x",
            connections,
            "-s",
            connections,
            "-k",
            "1M",
            "--disk-cache=0",
            "--file-allocation=none",
            "--continue=true",
            "--allow-overwrite=true",
            "--auto-file-renaming=false",
            "--max-tries=5",
            "--retry-wait=2",
            "--timeout=20",
            "--connect-timeout=15",
            "--lowest-speed-limit=10K",
            "--summary-interval=1",
            "--console-log-level=notice",
            "-d",
            str(blobs_dir),
            "-o",
            incomplete_path.name,
        ]
        # 仅当目标仍在 huggingface.co（非预签名 S3/GCS 直链）时附带 Bearer Token，防云存储 400
        host = (urlparse(location).hostname or "").lower()
        if token and (host.endswith("huggingface.co") or host.endswith("hf.co")):
            cmd.extend(["--header", f"Authorization: Bearer {token}"])
        cmd.append(location)

        logger.info(
            "启动 aria2c %s 并发高速下载 %s（%.2f GB）...",
            connections,
            short_name,
            expected_size / (1024**3) if expected_size > 0 else 0.0,
        )

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        # 读取 aria2c 实时输出的最新进度（兼容 \r 刷新与 \n 换行）
        latest_state: dict[str, float] = {"dl": 0.0, "spd": 0.0, "updated": 0.0}
        state_lock = threading.Lock()
        tail_lines: deque[str] = deque(maxlen=8)

        def _read_stdout() -> None:
            assert proc.stdout is not None
            buf = ""
            while True:
                ch = proc.stdout.read(256)
                if not ch:
                    break
                buf += ch
                parts = re.split(r"[\r\n]+", buf)
                buf = parts[-1]
                for seg in parts[:-1]:
                    cleaned = seg.strip()
                    if not cleaned:
                        continue
                    tail_lines.append(cleaned)
                    parsed = _parse_aria2_progress(cleaned)
                    if parsed is not None:
                        dl_b, _tot_b, spd_mb = parsed
                        with state_lock:
                            latest_state["dl"] = float(dl_b)
                            latest_state["spd"] = float(spd_mb)
                            latest_state["updated"] = time.monotonic()

        reader = threading.Thread(target=_read_stdout, daemon=True)
        reader.start()

        last_emit = 0.0
        last_fadvise_bytes = 0
        try:
            while proc.poll() is None:
                if stop_event is not None and stop_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.5)
                    raise DownloadCancelledError(f"已中止 aria2c 下载：{short_name}")

                now = time.monotonic()
                if (now - last_emit) >= 0.8:
                    last_emit = now
                    with state_lock:
                        dl_b = latest_state["dl"]
                        spd_mb = latest_state["spd"]
                        has_parsed = latest_state["updated"] > 0.0
                    if not has_parsed and incomplete_path.is_file():
                        try:
                            st = incomplete_path.stat()
                            # POSIX 使用实际落盘块数，避免稀疏文件 st_size 虚高
                            blocks = getattr(st, "st_blocks", 0)
                            dl_b = float(blocks * 512) if blocks > 0 else float(st.st_size)
                        except OSError:
                            dl_b = 0.0
                    if expected_size > 0:
                        dl_b = min(dl_b, float(expected_size))
                    # 边下边每 512 MiB 释放一次内核文件页缓存，防止高速写盘顶爆 Colab 容器内存
                    if int(dl_b) - last_fadvise_bytes >= _FADVISE_STEP_BYTES:
                        last_fadvise_bytes = int(dl_b)
                        _drop_file_page_cache(incomplete_path, sync=True)
                    cur_done = base_completed_bytes + int(dl_b)
                    frac = min(cur_done / total_bytes, 0.995) if total_bytes > 0 else 0.0
                    rem_mb = max(total_bytes - cur_done, 0) / (1024**2)
                    eta_s = rem_mb / spd_mb if spd_mb > 0.1 else None
                    emit(
                        frac,
                        cur_done / (1024**3),
                        total_gb,
                        spd_mb if has_parsed else None,
                        eta_s,
                        f"{short_name} [aria2c×{connections}]",
                    )
                time.sleep(0.2)
        finally:
            reader.join(timeout=1.5)

        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"已中止 aria2c 下载：{short_name}")

        if proc.returncode != 0 or not incomplete_path.is_file():
            logger.warning(
                "aria2c 下载 %s 退出码=%s（末尾输出：%s），将回退标准断点续传通道。",
                short_name,
                proc.returncode,
                " | ".join(list(tail_lines)[-2:]),
            )
            return None

        actual_size = incomplete_path.stat().st_size
        if expected_size > 0 and actual_size != expected_size:
            logger.warning(
                "aria2c 下载 %s 体积校验不一致（实际 %d != 期望 %d），将回退标准通道。",
                short_name,
                actual_size,
                expected_size,
            )
            return None

        # 原子落位到 HF 标准 blobs/ + refs/main + snapshots/ 软链，并立即释放页缓存
        os.replace(incomplete_path, blob_path)
        _drop_file_page_cache(blob_path, sync=True)
        aria2_ctrl = blobs_dir / f"{incomplete_path.name}.aria2"
        if aria2_ctrl.exists():
            aria2_ctrl.unlink(missing_ok=True)
        refs_dir.mkdir(parents=True, exist_ok=True)
        (refs_dir / "main").write_text(commit_hash, encoding="utf-8")
        _link_or_copy_blob(blob_path, snapshot_path)
        return snapshot_path


def _try_parallel_range_download_into_hf_cache(
    *,
    hf_hub: Any,
    repo_id: str,
    rfilename: str,
    cache_dir: Path,
    token: str | None,
    short_name: str,
    file_size_bytes: int,
    base_completed_bytes: int,
    total_bytes: int,
    total_gb: float,
    emit: ProgressEmitFn,
    stop_event: threading.Event | None = None,
    max_workers: int | None = None,
    chunk_bytes: int = _PARALLEL_CHUNK_BYTES,
) -> Path | None:
    """内置纯 Python 多连接 HTTP Range 并发下载器（默认 12 并发，无需安装 aria2）。

    突破 Hugging Face 单连接 ~50 MB/s 限速：按 16 MB 切块并行拉取，每块独立 25s 读超时重试，
    零稀疏文件进度失真，收到 stop_event 后 0.1 秒内全线程秒停，完成后原子落位到 HF 标准缓存。
    """
    if os.environ.get("H3_DISABLE_PARALLEL_RANGE", "0") == "1":
        return None
    if not (hasattr(hf_hub, "hf_hub_url") and hasattr(hf_hub, "get_hf_file_metadata")):
        return None

    resolved = _resolve_hf_blob_meta(
        hf_hub,
        repo_id=repo_id,
        rfilename=rfilename,
        token=token,
        file_size_bytes=file_size_bytes,
        caller_label="并发 Range",
    )
    if resolved is None:
        return None
    etag, commit_hash, location, expected_size = resolved
    if expected_size < _ARIA2_MIN_FILE_BYTES:
        return None

    repo_folder = cache_dir / f"models--{repo_id.replace('/', '--')}"
    blobs_dir = repo_folder / "blobs"
    refs_dir = repo_folder / "refs"
    blob_path = blobs_dir / etag
    snapshot_path = repo_folder / "snapshots" / commit_hash / rfilename

    with _get_etag_lock(repo_id, etag):
        # 1. 缓存已存在且字节完整：0 秒直接命中
        if blob_path.is_file() and blob_path.stat().st_size == expected_size:
            refs_dir.mkdir(parents=True, exist_ok=True)
            (refs_dir / "main").write_text(commit_hash, encoding="utf-8")
            if not snapshot_path.exists():
                _link_or_copy_blob(blob_path, snapshot_path)
            logger.info("命中本地缓存（跳过下载）：%s", short_name)
            return snapshot_path

        _ensure_sufficient_disk_space(cache_dir, expected_size, label=short_name)

        return _run_parallel_range_locked(
            hf_hub=hf_hub,
            repo_id=repo_id,
            rfilename=rfilename,
            token=token,
            short_name=short_name,
            location=location,
            commit_hash=commit_hash,
            expected_size=expected_size,
            blobs_dir=blobs_dir,
            refs_dir=refs_dir,
            blob_path=blob_path,
            snapshot_path=snapshot_path,
            etag=etag,
            base_completed_bytes=base_completed_bytes,
            total_bytes=total_bytes,
            total_gb=total_gb,
            emit=emit,
            stop_event=stop_event,
            max_workers=max_workers,
            chunk_bytes=chunk_bytes,
        )


def _run_parallel_range_locked(
    *,
    hf_hub: Any,
    repo_id: str,
    rfilename: str,
    token: str | None,
    short_name: str,
    location: str,
    commit_hash: str,
    expected_size: int,
    blobs_dir: Path,
    refs_dir: Path,
    blob_path: Path,
    snapshot_path: Path,
    etag: str,
    base_completed_bytes: int,
    total_bytes: int,
    total_gb: float,
    emit: ProgressEmitFn,
    stop_event: threading.Event | None,
    max_workers: int | None,
    chunk_bytes: int,
) -> Path | None:
    # 2. 确定并发数（默认 12 并发，Colab 上可将单流 55 MB/s 拉高至 350-600 MB/s）
    if max_workers is None:
        raw_workers = os.environ.get("H3_DOWNLOAD_WORKERS", "12").strip()
        workers = int(raw_workers) if raw_workers.isdigit() and int(raw_workers) >= 2 else 12
    else:
        workers = max(2, max_workers)

    # 先发一次 1 字节探测确认服务端支持 HTTP 206 Range
    url_lock = threading.Lock()
    active_url = [location]

    def _headers_for(url: str, rng: str) -> dict[str, str]:
        hdrs = {"Range": rng, "User-Agent": "h3-combo/parallel-range"}
        host = (urlparse(url).hostname or "").lower()
        if token and (host.endswith("huggingface.co") or host.endswith("hf.co")):
            hdrs["Authorization"] = f"Bearer {token}"
        return hdrs

    def _refresh_url() -> str:
        with url_lock:
            refresh_hf_url = hf_hub.hf_hub_url(repo_id=repo_id, filename=rfilename)
            fresh = hf_hub.get_hf_file_metadata(url=refresh_hf_url, token=token)
            new_loc = str(getattr(fresh, "location", "") or "").strip()
            if new_loc:
                active_url[0] = new_loc
            return active_url[0]

    timeout = httpx.Timeout(connect=15.0, read=25.0, write=25.0, pool=15.0)
    limits = httpx.Limits(max_connections=workers + 4, max_keepalive_connections=workers + 4)

    blobs_dir.mkdir(parents=True, exist_ok=True)
    incomplete_path = blobs_dir / f"{etag}.range.incomplete"

    chunks: list[tuple[int, int]] = []
    offset = 0
    while offset < expected_size:
        end = min(offset + chunk_bytes - 1, expected_size - 1)
        chunks.append((offset, end))
        offset = end + 1

    workers = min(workers, len(chunks))
    logger.info(
        "启动内置 %d 并发 HTTP Range 高速下载 %s（%.2f GB，共 %d 块）...",
        workers,
        short_name,
        expected_size / (1024**3),
        len(chunks),
    )

    progress_lock = threading.Lock()
    write_lock = threading.Lock()
    done_file_bytes = [0]
    samples: deque[tuple[float, int]] = deque([(time.monotonic(), 0)], maxlen=10)
    pwrite_fn: Any = getattr(os, "pwrite", None)

    # 预创建目标大小文件（稀疏占位，零阻塞）
    with incomplete_path.open("wb") as pre_f:
        pre_f.truncate(expected_size)

    fd = os.open(
        str(incomplete_path),
        os.O_RDWR | getattr(os, "O_BINARY", 0),
    )

    def _write_at(pos: int, data: bytes) -> None:
        if pwrite_fn is not None:
            written = 0
            view = memoryview(data)
            while written < len(data):
                n = int(pwrite_fn(fd, view[written:], pos + written))
                if n <= 0:
                    msg = "磁盘写入失败（pwrite 返回 0 字节）。"
                    raise OSError(msg)
                written += n
            return
        with write_lock:
            os.lseek(fd, pos, os.SEEK_SET)
            written = 0
            view = memoryview(data)
            while written < len(data):
                n = os.write(fd, view[written:])
                if n <= 0:
                    msg = "磁盘写入失败（write 返回 0 字节）。"
                    raise OSError(msg)
                written += n

    def _check_cancelled() -> None:
        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"已取消并发下载：{short_name}")

    def _fetch_chunk_once(client: httpx.Client, start: int, end: int) -> int:
        chunk_len = end - start + 1
        received_box = [0]

        def _stream_body() -> int:
            cur_pos = start
            with url_lock:
                cur_url = active_url[0]
            hdrs = _headers_for(cur_url, f"bytes={start}-{end}")
            with client.stream("GET", cur_url, headers=hdrs, follow_redirects=True) as resp:
                if resp.status_code in (401, 403):
                    _refresh_url()
                    msg = f"预签名直链状态 {resp.status_code}，已刷新直链重试"
                    raise httpx.HTTPStatusError(msg, request=resp.request, response=resp)
                if resp.status_code != 206:
                    msg = f"服务端未返回 HTTP 206（实际 {resp.status_code}）"
                    raise RuntimeError(msg)
                for piece in resp.iter_bytes(chunk_size=256 * 1024):
                    _check_cancelled()
                    if not piece:
                        continue
                    _write_at(cur_pos, piece)
                    piece_len = len(piece)
                    cur_pos += piece_len
                    received_box[0] += piece_len
                    with progress_lock:
                        done_file_bytes[0] += piece_len
            if received_box[0] != chunk_len:
                msg = f"分块长度不足（实际 {received_box[0]} != 期望 {chunk_len}）"
                raise OSError(msg)
            # 每写完一个 16 MB 分块即通知内核释放对应区间页缓存，100 GB 权重几乎 0 内存增长
            _drop_file_page_cache(fd, start, chunk_len, sync=False)
            return received_box[0]

        try:
            return _stream_body()
        except Exception:
            if received_box[0] > 0:
                with progress_lock:
                    done_file_bytes[0] = max(0, done_file_bytes[0] - received_box[0])
            raise

    def _download_chunk(client: httpx.Client, start: int, end: int) -> None:
        last_exc: Exception | None = None
        for attempt in range(1, 6):
            _check_cancelled()
            try:
                _fetch_chunk_once(client, start, end)
            except DownloadCancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < 5:
                    time.sleep(min(0.8 * attempt, 3.0))
            else:
                return
        assert last_exc is not None
        raise last_exc

    fd_closed = False

    def _close_fd() -> None:
        nonlocal fd_closed
        if not fd_closed:
            fd_closed = True
            with contextlib.suppress(OSError):
                os.close(fd)

    failed_exc: Exception | None = None
    try:
        with (
            httpx.Client(timeout=timeout, limits=limits) as client,
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-range-dl") as pool,
        ):
            futures: set[Future[None]] = {
                pool.submit(_download_chunk, client, s, e) for s, e in chunks
            }
            last_emit = 0.0
            while futures:
                if stop_event is not None and stop_event.is_set():
                    for fut in futures:
                        fut.cancel()
                    _check_cancelled()

                done_set, futures = wait(futures, timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in done_set:
                    fut_exc = fut.exception()
                    if fut_exc is not None:
                        for rem in futures:
                            rem.cancel()
                        if isinstance(fut_exc, DownloadCancelledError):
                            raise fut_exc
                        failed_exc = (
                            fut_exc
                            if isinstance(fut_exc, Exception)
                            else RuntimeError(str(fut_exc))
                        )
                        futures.clear()
                        break

                now = time.monotonic()
                if (now - last_emit) >= 0.8:
                    last_emit = now
                    with progress_lock:
                        cur_file = min(done_file_bytes[0], expected_size)
                    samples.append((now, cur_file))
                    while len(samples) > 2 and (now - samples[0][0]) > 4.0:
                        samples.popleft()
                    win_dt = max(now - samples[0][0], 0.001)
                    win_db = max(cur_file - samples[0][1], 0)
                    spd_mb = (win_db / (1024**2)) / win_dt if win_dt >= 0.4 else 0.0
                    cur_done = base_completed_bytes + cur_file
                    frac = min(cur_done / total_bytes, 0.995) if total_bytes > 0 else 0.0
                    rem_mb = max(total_bytes - cur_done, 0) / (1024**2)
                    eta_s = rem_mb / spd_mb if spd_mb > 0.1 else None
                    emit(
                        frac,
                        cur_done / (1024**3),
                        total_gb,
                        spd_mb,
                        eta_s,
                        f"{short_name} [×{workers}并发]",
                    )
    except DownloadCancelledError:
        _close_fd()
        incomplete_path.unlink(missing_ok=True)
        raise
    finally:
        _close_fd()

    if failed_exc is not None:
        incomplete_path.unlink(missing_ok=True)
        logger.warning(
            "内置 %d 并发 Range 下载 %s 失败（%s），将回退标准断点续传通道。",
            workers,
            short_name,
            failed_exc,
        )
        return None

    actual_size = incomplete_path.stat().st_size if incomplete_path.is_file() else 0
    if actual_size != expected_size:
        incomplete_path.unlink(missing_ok=True)
        logger.warning(
            "内置并发 Range 下载 %s 体积校验不一致（%d != %d），回退标准通道。",
            short_name,
            actual_size,
            expected_size,
        )
        return None

    os.replace(incomplete_path, blob_path)
    _drop_file_page_cache(blob_path, sync=True)
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text(commit_hash, encoding="utf-8")
    _link_or_copy_blob(blob_path, snapshot_path)
    return snapshot_path


class DownloadCancelledError(RuntimeError):
    """下载过程被用户切换模型或取消请求主动中断时抛出。"""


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

    def publish(description: str, current: float, total: float, elapsed: float) -> None:
        progress = min(max(current / total, 0.0), 1.0) if total > 0 else 0.0
        dl_gb = current / (1024**3)
        tot_gb = total / (1024**3)
        speed_mb_s = (current / (1024**2)) / elapsed
        remain_bytes = max(total - current, 0.0)
        eta_s = (remain_bytes / (1024**2)) / speed_mb_s if speed_mb_s > 0.05 else None
        fname = description or "weights.safetensors"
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

    return make_byte_progress_class(publish, min_interval_s)


def make_byte_progress_class(
    publish: Callable[[str, float, float, float], None], min_interval_s: float
) -> type[Any]:
    """复用 Hub 进度适配器，回传文件名、已下载字节、总字节和墙钟秒数。"""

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
            publish(self.desc, self.n, self.total, elapsed)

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


def _download_one_file_resilient(
    *,
    hf_hub: Any,
    repo_id: str,
    rfilename: str,
    cache_dir: Path,
    token: str | None,
    short_name: str,
    file_size_bytes: int,
    base_completed_bytes: int,
    total_bytes: int,
    total_gb: float,
    emit: ProgressEmitFn,
    stop_event: threading.Event | None = None,
    stall_timeout_s: float = 35.0,
    max_retries: int = 5,
    poll_interval_s: float = 0.5,
) -> Path:
    """带 aria2c 16 并发 -> 内置 12 并发 HTTP Range -> 断流续传三级高速单文件下载器。"""
    aria2_path = _try_aria2c_download_into_hf_cache(
        hf_hub=hf_hub,
        repo_id=repo_id,
        rfilename=rfilename,
        cache_dir=cache_dir,
        token=token,
        short_name=short_name,
        file_size_bytes=file_size_bytes,
        base_completed_bytes=base_completed_bytes,
        total_bytes=total_bytes,
        total_gb=total_gb,
        emit=emit,
        stop_event=stop_event,
    )
    if aria2_path is not None:
        return aria2_path

    range_path = _try_parallel_range_download_into_hf_cache(
        hf_hub=hf_hub,
        repo_id=repo_id,
        rfilename=rfilename,
        cache_dir=cache_dir,
        token=token,
        short_name=short_name,
        file_size_bytes=file_size_bytes,
        base_completed_bytes=base_completed_bytes,
        total_bytes=total_bytes,
        total_gb=total_gb,
        emit=emit,
        stop_event=stop_event,
    )
    if range_path is not None:
        return range_path

    before_bytes = _scan_dir_bytes(_repo_cache_dir(cache_dir, repo_id))
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"下载已取消：{short_name}")

        done_event = threading.Event()
        result_box: list[str] = []
        error_box: list[Exception] = []

        def _worker(
            _res: list[str] = result_box,
            _err: list[Exception] = error_box,
            _done: threading.Event = done_event,
        ) -> None:
            try:
                path_str = hf_hub.hf_hub_download(
                    repo_id=repo_id,
                    filename=rfilename,
                    cache_dir=str(cache_dir),
                    token=token,
                )
                _res.append(str(path_str))
            except Exception as exc:  # pragma: no cover - verified via retry test
                _err.append(exc)
            finally:
                _done.set()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        now0 = time.monotonic()
        last_growth_ts = now0
        last_emit_ts = 0.0
        last_seen_bytes = _scan_dir_bytes(_repo_cache_dir(cache_dir, repo_id))
        # 近 ~3 秒滑动窗口样本，用于计算真实瞬时网速（停滞时立即归零，不再缓慢衰减误导）
        samples: deque[tuple[float, int]] = deque([(now0, last_seen_bytes)], maxlen=8)
        stalled = False

        while not done_event.wait(poll_interval_s):
            if stop_event is not None and stop_event.is_set():
                raise DownloadCancelledError(f"下载已取消：{short_name}")

            now = time.monotonic()
            cur_dir_bytes = _scan_dir_bytes(_repo_cache_dir(cache_dir, repo_id))
            if cur_dir_bytes > last_seen_bytes:
                last_seen_bytes = cur_dir_bytes
                last_growth_ts = now

            samples.append((now, cur_dir_bytes))
            while len(samples) > 2 and (now - samples[0][0]) > 4.0:
                samples.popleft()

            stalled_for = now - last_growth_ts
            delta_file = max(cur_dir_bytes - before_bytes, 0)
            if file_size_bytes > 0:
                delta_file = min(delta_file, file_size_bytes)
            cur_done = base_completed_bytes + delta_file

            win_dt = max(now - samples[0][0], 0.001)
            win_db = max(cur_dir_bytes - samples[0][1], 0)
            inst_speed_mb = (win_db / (1024**2)) / win_dt if win_dt >= 0.4 else 0.0

            if stalled_for >= stall_timeout_s:
                stalled = True
                logger.warning(
                    "分片 %s 连续 %.0fs 无字节增长（卡在 %.2f GB），"
                    "将自动发起第 %d/%d 次断点续传重连...",
                    short_name,
                    stalled_for,
                    delta_file / (1024**3),
                    attempt + 1,
                    max_retries,
                )
                break

            if (now - last_emit_ts) >= 1.0:
                last_emit_ts = now
                frac = min(cur_done / total_bytes, 0.995) if total_bytes > 0 else 0.0
                rem_mb = max(total_bytes - cur_done, 0) / (1024**2)
                eta_s = rem_mb / inst_speed_mb if inst_speed_mb > 0.1 else None
                display_name = (
                    f"{short_name} · 停滞 {int(stalled_for)}s"
                    if stalled_for >= 8.0
                    else (
                        f"{short_name} · 重试 {attempt}/{max_retries}"
                        if attempt > 1
                        else short_name
                    )
                )
                emit(frac, cur_done / (1024**3), total_gb, inst_speed_mb, eta_s, display_name)

        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"下载已取消：{short_name}")

        if not stalled and result_box:
            out_path = Path(result_box[0])
            _drop_file_page_cache(out_path, sync=True)
            return out_path

        if stalled:
            last_err = TimeoutError(f"分片 {short_name} 连续 {stall_timeout_s:.0f}s 断流停滞")
        elif error_box:
            last_err = error_box[0]
            logger.warning(
                "分片 %s 下载异常（第 %d/%d 次）：%s",
                short_name,
                attempt,
                max_retries,
                last_err,
            )

        if attempt < max_retries:
            backoff_s = min(1.5 * attempt, 5.0)
            deadline = time.monotonic() + backoff_s
            while time.monotonic() < deadline:
                if stop_event is not None and stop_event.is_set():
                    raise DownloadCancelledError(f"下载已取消：{short_name}")
                time.sleep(min(0.2, max(deadline - time.monotonic(), 0.0)))

    assert last_err is not None
    raise last_err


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
    stall_timeout_s: float = 35.0,
    max_retries: int = 5,
) -> Path | None:
    """参考 Wan2GP 的可靠逐文件下载策略：禁用易卡死的 Xet + 断流自动续传重连 + 实时瞬时网速。

    1. 默认设置 HF_HUB_DISABLE_XET=1 与 HF_HUB_DOWNLOAD_TIMEOUT=30 规避长连接僵死；
    2. 若提供 `weight_file`（如 Unsloth 预量化单文件 `.safetensors`），
       仅精确拉取该单文件并返回本地路径，绝不下载同仓库内的其他精度冗余文件；
    3. 每个分片内置 35s 无字节增长自动断点续传重试（最多 5 次）与近 3 秒滑动窗口瞬时网速，
       并在收到 `stop_event` 取消信号后 0.5 秒内立即中断返回。
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "20")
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

    if stop_event is not None and stop_event.is_set():
        raise DownloadCancelledError(f"下载已取消：{component_name}")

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
        _emit(0.0, 0.0, total_gb, None, None, short_name)
        file_start = time.monotonic()
        local_path = _download_one_file_resilient(
            hf_hub=hf_hub,
            repo_id=repo_id,
            rfilename=clean_file,
            cache_dir=cache_dir,
            token=token,
            short_name=short_name,
            file_size_bytes=target_bytes,
            base_completed_bytes=0,
            total_bytes=target_bytes,
            total_gb=total_gb,
            emit=_emit,
            stop_event=stop_event,
            stall_timeout_s=stall_timeout_s,
            max_retries=max_retries,
        )
        elapsed_f = max(time.monotonic() - file_start, 0.1)
        spd_f = (target_bytes / (1024**2)) / elapsed_f
        logger.info("单文件完成 %s（耗时 %.1fs，均速 %.1f MB/s）", short_name, elapsed_f, spd_f)
        _emit(1.0, total_gb, total_gb, spd_f, 0.0, short_name)
        return local_path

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
    for idx, (rfilename, fsize) in enumerate(file_entries, start=1):
        if stop_event is not None and stop_event.is_set():
            raise DownloadCancelledError(f"下载已取消：{component_name}")
        short_name = f"[{idx}/{len(file_entries)}] {Path(rfilename).name}"
        file_gb = fsize / (1024**3)
        logger.info("下载分片 %s（%.2f GB）...", short_name, file_gb)
        _emit(
            completed_bytes / total_bytes if total_bytes > 0 else 0.0,
            completed_bytes / (1024**3),
            total_gb,
            None,
            None,
            short_name,
        )
        file_start = time.monotonic()
        _download_one_file_resilient(
            hf_hub=hf_hub,
            repo_id=repo_id,
            rfilename=rfilename,
            cache_dir=cache_dir,
            token=token,
            short_name=short_name,
            file_size_bytes=fsize,
            base_completed_bytes=completed_bytes,
            total_bytes=total_bytes,
            total_gb=total_gb,
            emit=_emit,
            stop_event=stop_event,
            stall_timeout_s=stall_timeout_s,
            max_retries=max_retries,
        )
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
