from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import shutil
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from h3_combo.catalog import coerce_feature_id

logger = logging.getLogger(__name__)


_EXPLICIT_MIME_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".json": "application/json",
    ".csv": "text/csv",
    ".zip": "application/zip",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".txt": "text/plain; charset=utf-8",
}


class _CleanupJobLike(Protocol):
    status: Any
    created_at: datetime
    finished_at: datetime | None


def guess_mime(filename: str) -> str:
    """依据文件扩展名解析产物 MIME 类型（优先显式映射表以兼容 Windows 注册表缺失）。"""
    ext = Path(filename).suffix.lower()
    if ext in _EXPLICIT_MIME_MAP:
        return _EXPLICIT_MIME_MAP[ext]
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def hash_file_sha256(path: Path) -> str:
    """分块计算产物文件的 SHA-256 摘要，避免大视频一次性读入内存。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def meta_path(output_dir: Path) -> Path:
    """返回任务元数据快照文件路径 `outputs/<job_id>/meta.json`。"""
    return output_dir / "meta.json"


def persist_snapshot_meta(output_dir: Path, job_id: str, snapshot: Any) -> None:
    """将终态或阶段性任务快照落盘到 `outputs/<job_id>/meta.json`。"""
    if not output_dir.exists():
        return
    try:
        meta_path(output_dir).write_text(
            snapshot.model_dump_json(indent=2, exclude={"preview_data_url"}),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("持久化任务元数据失败（job=%s）：%s", job_id, exc)


def load_snapshot_from_disk(
    output_root: Path,
    job_id: str,
    snapshot_cls: type[Any],
) -> tuple[Any, list[Any], dict[str, Path], list[Any], dict[str, Path]] | None:
    """从 `outputs/<job_id>/meta.json` 反序列化历史任务快照，兼容旧版功能 ID 与旧字段。"""
    job_dir = output_root / job_id
    meta_file = meta_path(job_dir)
    if not meta_file.is_file():
        return None
    try:
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if "feature_id" in raw:
                raw["feature_id"] = coerce_feature_id(str(raw["feature_id"])).value
            allowed = set(snapshot_cls.model_fields.keys())
            raw = {k: v for k, v in raw.items() if k in allowed}
        snap = snapshot_cls.model_validate(raw)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.debug("忽略损坏或不兼容的任务元数据 %s：%s", meta_file, exc)
        return None

    fallback_ts = round((snap.started_at or snap.created_at).timestamp(), 3)
    artifact_paths: dict[str, Path] = {}
    valid_artifacts: list[Any] = []
    for art in snap.artifacts:
        fpath = job_dir / Path(art.filename).name
        if fpath.is_file():
            artifact_paths[art.filename] = fpath.resolve()
            if getattr(art, "generated_at", None) is None:
                art = art.model_copy(update={"generated_at": fallback_ts})
            valid_artifacts.append(art)

    refs_dir = job_dir / "refs"
    reference_paths: dict[str, Path] = {}
    valid_references: list[Any] = []
    for ref in getattr(snap, "references", ()):
        safe_name = Path(ref.filename).name
        rpath = refs_dir / safe_name
        if not rpath.is_file():
            continue
        reference_paths[ref.filename] = rpath.resolve()
        thumb_url = getattr(ref, "thumbnail_url", None)
        if isinstance(thumb_url, str) and thumb_url:
            thumb_name = Path(thumb_url).name
            tpath = refs_dir / thumb_name
            if tpath.is_file():
                reference_paths[thumb_name] = tpath.resolve()
            else:
                ref = ref.model_copy(update={"thumbnail_url": None})
        valid_references.append(ref)

    return snap, valid_artifacts, artifact_paths, valid_references, reference_paths


def cleanup_output_dirs(
    *,
    output_root: Path,
    jobs: dict[str, Any],
    active_ids: set[str],
    active_statuses: tuple[Any, ...],
    ttl_hours: float,
    max_gb: float,
    on_remove: Callable[[str], Any] | None = None,
) -> list[str]:
    """按过期时间（TTL）与磁盘容量配额（GB）清理最老已完成任务目录，保护宿主机磁盘。"""
    if ttl_hours <= 0.0 and max_gb <= 0.0:
        return []
    if not output_root.is_dir():
        return []

    candidates: list[tuple[datetime, str, Path, int]] = []
    for entry in output_root.iterdir():
        if not entry.is_dir() or entry.name in active_ids:
            continue
        rec: _CleanupJobLike | None = jobs.get(entry.name)
        if rec is not None and rec.status in active_statuses:
            continue
        ts = (
            rec.finished_at or rec.created_at
            if rec is not None
            else datetime.fromtimestamp(entry.stat().st_mtime, tz=UTC)
        )
        size_bytes = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
        candidates.append((ts, entry.name, entry, size_bytes))

    candidates.sort(key=lambda item: item[0])
    now = datetime.now(UTC)
    removed_ids: list[str] = []

    remaining: list[tuple[datetime, str, Path, int]] = []
    if ttl_hours > 0.0:
        cutoff = now - timedelta(hours=ttl_hours)
        for item in candidates:
            ts, jid, path, _size = item
            if ts < cutoff:
                shutil.rmtree(path, ignore_errors=True)
                if on_remove is not None:
                    on_remove(jid)
                removed_ids.append(jid)
            else:
                remaining.append(item)
    else:
        remaining = candidates

    if max_gb > 0.0:
        max_bytes = int(max_gb * 1024 * 1024 * 1024)
        total_bytes = sum(item[3] for item in remaining)
        for _ts, jid, path, size_bytes in remaining:
            if total_bytes <= max_bytes:
                break
            shutil.rmtree(path, ignore_errors=True)
            if on_remove is not None:
                on_remove(jid)
            removed_ids.append(jid)
            total_bytes -= size_bytes

    return removed_ids
