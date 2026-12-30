from __future__ import annotations

import shutil
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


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

    def __init__(
        self,
        upload_root: Path,
        *,
        max_assets: int = 128,
        max_total_bytes: int = 2 * 1024**3,
        ttl_seconds: float = 6 * 3600.0,
    ) -> None:
        self._root = upload_root
        self._root.mkdir(parents=True, exist_ok=True)
        self._max_assets = max_assets
        self._max_total_bytes = max_total_bytes
        self._ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._records: dict[str, tuple[AssetRecord, Path]] = {}

    def _delete_asset_locked(self, asset_id: str) -> int:
        item = self._records.pop(asset_id, None)
        if item is None:
            return 0
        record, target_path = item
        asset_dir = target_path.parent
        if asset_dir != self._root:
            shutil.rmtree(asset_dir, ignore_errors=True)
        elif target_path.is_file():
            target_path.unlink(missing_ok=True)
        return record.size_bytes

    def _prune_locked(self, *, keep_asset_id: str | None = None) -> None:
        now = datetime.now(UTC)
        if self._ttl_seconds > 0:
            expired = [
                aid
                for aid, (rec, _path) in self._records.items()
                if aid != keep_asset_id
                and (now - rec.uploaded_at).total_seconds() >= self._ttl_seconds
            ]
            for aid in expired:
                self._delete_asset_locked(aid)

        total_bytes = sum(rec.size_bytes for rec, _path in self._records.values())
        if (self._max_assets <= 0 or len(self._records) <= self._max_assets) and (
            self._max_total_bytes <= 0 or total_bytes <= self._max_total_bytes
        ):
            return

        oldest_first = sorted(
            (
                (aid, rec.uploaded_at)
                for aid, (rec, _path) in self._records.items()
                if aid != keep_asset_id
            ),
            key=lambda item: item[1],
        )
        for aid, _uploaded_at in oldest_first:
            over_count = self._max_assets > 0 and len(self._records) > self._max_assets
            over_bytes = self._max_total_bytes > 0 and total_bytes > self._max_total_bytes
            if not over_count and not over_bytes:
                break
            total_bytes -= self._delete_asset_locked(aid)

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
            self._prune_locked(keep_asset_id=asset_id)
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
            self._prune_locked(keep_asset_id=asset_id)
        return record

    def resolve_record_and_path(self, asset_id: str) -> tuple[AssetRecord, Path]:
        with self._lock:
            item = self._records.get(asset_id)
            if item is None or not item[1].is_file():
                msg = f"未找到上传素材 '{asset_id}'。"
                raise KeyError(msg)
            return item

    def resolve_path(self, asset_id: str) -> Path:
        return self.resolve_record_and_path(asset_id)[1]
