"""任务输入参考素材归档（硬链接优先 + 视频首帧缩略图生成）。"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from h3_combo.pipelines.media_io import extract_video_frame, save_thumbnail_webp
from h3_combo.scheduler.history_store import guess_mime
from h3_combo.scheduler.models import ReferenceInputMeta, ReferenceRole

logger = logging.getLogger(__name__)


def archive_job_references(
    *,
    job_id: str,
    output_dir: Path,
    payload: dict[str, Any],
    allow_mock: bool,
) -> tuple[list[ReferenceInputMeta], dict[str, Path]]:
    """将任务提交时的参考素材归档至 outputs/<job_id>/refs/（硬链接优先，零额外磁盘占用）。"""
    entries: list[tuple[ReferenceRole, str, str, Path]] = []
    first_frame = payload.get("first_frame_path")
    if isinstance(first_frame, (str, Path)) and str(first_frame).strip():
        entries.append(("first_frame", "首帧", "first_frame", Path(first_frame)))
    last_frame = payload.get("last_frame_path")
    if isinstance(last_frame, (str, Path)) and str(last_frame).strip():
        entries.append(("last_frame", "尾帧", "last_frame", Path(last_frame)))
    for idx, raw in enumerate(payload.get("reference_image_paths") or (), start=1):
        if isinstance(raw, (str, Path)) and str(raw).strip():
            entries.append(("image", f"<Picture {idx}>", f"picture_{idx}", Path(raw)))
    for idx, raw in enumerate(payload.get("reference_video_paths") or (), start=1):
        if isinstance(raw, (str, Path)) and str(raw).strip():
            entries.append(("video", f"<Video {idx}>", f"video_{idx}", Path(raw)))
    for idx, raw in enumerate(payload.get("reference_audio_paths") or (), start=1):
        if isinstance(raw, (str, Path)) and str(raw).strip():
            entries.append(("audio", f"<Audio {idx}>", f"audio_{idx}", Path(raw)))
    canvas_p = payload.get("canvas_path")
    if isinstance(canvas_p, (str, Path)) and str(canvas_p).strip():
        cp = Path(canvas_p)
        c_role: ReferenceRole = (
            "video" if cp.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv") else "image"
        )
        entries.append((c_role, "底图/底视频", "canvas", cp))
    mask_p = payload.get("mask_path")
    if isinstance(mask_p, (str, Path)) and str(mask_p).strip():
        entries.append(("image", "重绘遮罩", "mask", Path(mask_p)))
    ext_p = payload.get("extend_video_path")
    if isinstance(ext_p, (str, Path)) and str(ext_p).strip():
        entries.append(("video", "续写源视频", "extend_src", Path(ext_p)))
    dub_p = payload.get("dub_video_path")
    if isinstance(dub_p, (str, Path)) and str(dub_p).strip():
        entries.append(("video", "配音源视频", "dub_src", Path(dub_p)))

    references: list[ReferenceInputMeta] = []
    reference_paths: dict[str, Path] = {}
    if not entries:
        return references, reference_paths

    refs_dir = output_dir / "refs"
    for role, label, prefix, src in entries:
        if not src.is_file():
            continue
        refs_dir.mkdir(parents=True, exist_ok=True)
        suffix = src.suffix.lower() or ".bin"
        dst_name = f"{prefix}{suffix}"
        dst_path = refs_dir / dst_name
        try:
            if dst_path.exists():
                dst_path.unlink()
            try:
                os.link(src, dst_path)
            except OSError:
                shutil.copy2(src, dst_path)
        except OSError as exc:
            logger.warning("归档参考素材失败（job=%s, src=%s）：%s", job_id, src, exc)
            continue

        resolved = dst_path.resolve()
        ctype = guess_mime(resolved.name)
        thumb_url: str | None = None
        if role == "video":
            thumb_name = f"{prefix}.thumb.webp"
            thumb_path = refs_dir / thumb_name
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    frame_png = Path(tmp_dir) / f"{prefix}.png"
                    extract_video_frame(
                        resolved,
                        frame_png,
                        position="first",
                        allow_mock=allow_mock,
                    )
                    with Image.open(frame_png) as frame_img:
                        save_thumbnail_webp(frame_img.convert("RGB"), thumb_path)
                if thumb_path.is_file():
                    reference_paths[thumb_name] = thumb_path.resolve()
                    thumb_url = f"/jobs/{job_id}/references/{thumb_name}"
            except Exception as exc:
                logger.debug("生成参考视频封面失败（%s）：%s", resolved.name, exc)

        reference_paths[dst_name] = resolved
        references.append(
            ReferenceInputMeta(
                role=role,
                label=label,
                filename=dst_name,
                original_filename=src.name,
                content_type=ctype,
                size_bytes=resolved.stat().st_size,
                download_url=f"/jobs/{job_id}/references/{dst_name}",
                thumbnail_url=thumb_url,
            )
        )
    return references, reference_paths
