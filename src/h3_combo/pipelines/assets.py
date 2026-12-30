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
