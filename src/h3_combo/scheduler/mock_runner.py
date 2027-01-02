"""无 CUDA 显卡或 mock 仿真模式下的轻量占位渲染器。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe, is_diffusers_video_model
from h3_combo.catalog import FeatureId
from h3_combo.pipelines.media_io import (
    build_artifact_metadata,
    mux_video_and_audio_mp4,
    save_png_with_metadata,
    save_thumbnail_webp,
)


def render_mock_tela(
    *,
    job_id: str,
    feature_id: FeatureId,
    payload: dict[str, Any],
    prompt_preview: str,
    output_dir: Path,
    cancel_event: threading.Event,
    recipe: VideoRecipe | ImageRecipe,
    output: Path,
    notify: Callable[[str, float | None, int | None, str | None], None],
) -> tuple[dict[str, Any], list[Path]]:
    """无 CUDA 显卡或 mock 仿真模式下的快速占位渲染，保障全链路单测与本地前端联调。"""
    from h3_combo.tela_benchmark import encode_preview_data_url

    t0 = time.monotonic()
    image = isinstance(recipe, ImageRecipe)
    width = int(payload.get("width") or 1024)
    height = int(payload.get("height") or (1024 if image else 768))
    if width <= 0 or height <= 0:
        width, height = 1024, 1024
    steps = int(payload.get("steps") or recipe.steps)
    preview_img = Image.new("RGB", (160, 96 if not image else 160), color=(36, 54, 88))
    preview_draw = ImageDraw.Draw(preview_img)
    preview_draw.rectangle(
        [4, 4, preview_img.width - 5, preview_img.height - 5], outline=(96, 178, 255), width=2
    )
    preview_url = encode_preview_data_url(
        preview_img.tobytes(), preview_img.width, preview_img.height, max_side=160
    )
    notify(f"模拟 Tela 执行（{recipe.label}）", 0.5, max(1, steps // 2), preview_url)
    if cancel_event.is_set():
        raise InterruptedError("Mock Tela 任务已取消")

    if isinstance(recipe, ImageRecipe):
        use_native_rgba = bool(payload.get("native_rgba"))
        if use_native_rgba:
            canvas = Image.new("RGBA", (min(width, 1024), min(height, 1024)), color=(0, 0, 0, 0))
            draw = ImageDraw.Draw(canvas)
            draw.rounded_rectangle(
                [24, 24, canvas.width - 24, canvas.height - 24],
                radius=28,
                fill=(38, 62, 104, 235),
                outline=(110, 210, 255, 255),
                width=4,
            )
            draw.text((40, 44), f"Mock Native RGBA: {recipe.model}", fill=(240, 248, 255, 255))
            draw.text((40, 72), prompt_preview[:80], fill=(195, 225, 255, 255))
        else:
            canvas = Image.new("RGB", (min(width, 1024), min(height, 1024)), color=(28, 36, 56))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle(
                [12, 12, canvas.width - 12, canvas.height - 12],
                outline=(110, 175, 255),
                width=3,
            )
            draw.text((28, 28), f"Mock Tela: {recipe.model}", fill=(240, 248, 255))
            draw.text((28, 56), prompt_preview[:80], fill=(195, 220, 255))
        meta = build_artifact_metadata(
            job_id=job_id,
            feature_id=feature_id.value,
            payload=payload,
        )
        save_png_with_metadata(canvas, output, meta)
        outputs = [output]
        media: dict[str, Any] = {
            "width": canvas.width,
            "height": canvas.height,
            "format": "png",
            "mode": canvas.mode,
        }
    else:
        is_wan = is_diffusers_video_model(recipe.model)
        eff_fps = 16 if is_wan else 24
        frame = Image.new("RGB", (min(width, 640), min(height, 384)), color=(24, 42, 68))
        draw = ImageDraw.Draw(frame)
        draw.text((24, 24), f"Mock Video: {recipe.model} ({recipe.sampler})", fill=(240, 248, 255))
        draw.text((24, 52), prompt_preview[:80], fill=(195, 220, 255))
        mux_video_and_audio_mp4(
            [frame, frame],
            None,
            32000,
            output,
            fps=eff_fps,
            metadata_tag=f"job={job_id};mock=1",
            allow_mock=True,
        )
        thumb = output_dir / "thumb.webp"
        save_thumbnail_webp(frame, thumb)
        outputs = [output, thumb]
        media = {
            "width": width,
            "height": height,
            "fps": eff_fps,
            "duration_sec": float(payload.get("duration_sec", 5.0)),
            "has_audio": False if is_wan else bool(payload.get("generate_audio", True)),
        }

    elapsed = round(max(time.monotonic() - t0, 0.001), 4)
    metrics: dict[str, Any] = {
        "engine": "mock_tela",
        "elapsed_s": elapsed,
        "total_s": elapsed,
        "load_s": 0.0,
        "fetch_s": 0.0,
        "session_run": 1,
        "steps": steps,
        "stage_wall_s": {"mock": elapsed},
        "media": media,
    }
    return metrics, outputs
