from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from h3_combo.acceleration import AccelerationConfig, H3VideoVaeMode, resolve_acceleration_plan
from h3_combo.catalog import (
    COMPONENTS,
    FEATURES,
    ComponentId,
    FeatureId,
    FeatureModality,
    QuantMode,
    StorageTier,
    get_component_size_gb,
)
from h3_combo.config import AppSettings, HardwareProfile
from h3_combo.pipelines.media_io import (
    align_dimension,
    align_h3_num_frames,
    align_wan_num_frames,
    build_artifact_metadata,
    mux_video_and_audio_mp4,
    save_png_with_metadata,
    save_thumbnail_webp,
)
from h3_combo.scheduler.activity import ActivityPhase, ServerActivityTracker
from h3_combo.scheduler.queue import JobContext, JobStage, ProgressReporter


class H3MockEngine:
    """本地无卡开发与自动化测试使用的仿真引擎，真实生成按 job_id 隔离的 PNG/MP4 产物。"""

    def __init__(
        self,
        hardware: HardwareProfile,
        settings: AppSettings,
        activity: ServerActivityTracker | None = None,
    ) -> None:
        self.hardware = hardware
        self.settings = settings
        self._activity = activity

    def load_component(
        self,
        component_id: ComponentId,
        tier: StorageTier,
        quant_mode: QuantMode,
    ) -> dict[str, str]:
        """仿真下载分片并载入权重的实时进度，便于本地预览 WanGP 风格状态条。"""
        spec = COMPONENTS[component_id]
        size_gb = get_component_size_gb(spec, quant_mode)
        delay = min(self.settings.mock_step_delay_s, 0.25)

        if self._activity is not None:
            for frac in (0.35, 0.72, 1.0):
                dl_gb = size_gb * frac
                pct = frac * 100.0
                self._activity.update_loader(
                    phase=ActivityPhase.DOWNLOADING,
                    component_id=component_id,
                    component_name=spec.display_name,
                    filename=f"{component_id.value}.safetensors",
                    progress=frac * 0.8,
                    downloaded_gb=dl_gb,
                    total_gb=size_gb,
                    speed_mb_s=420.0,
                    eta_seconds=round((1.0 - frac) * 3.0, 1),
                    target_tier=tier,
                    message=(
                        f"正在下载 {spec.display_name}（{component_id.value}.safetensors · "
                        f"{pct:.0f}% · {dl_gb:.2f}/{size_gb:.2f} GB · 420.0 MB/s）"
                    ),
                )
                if delay > 0:
                    time.sleep(delay)

            self._activity.update_loader(
                phase=ActivityPhase.LOADING,
                component_id=component_id,
                component_name=spec.display_name,
                progress=0.92,
                target_tier=tier,
                message=f"正在将权重载入 {tier.value}：{spec.display_name}",
            )
            if delay > 0:
                time.sleep(delay)

        return {
            "component_id": component_id.value,
            "tier": tier.value,
            "quant_mode": quant_mode.value,
            "kind": "mock",
        }

    def _render_frame(
        self,
        *,
        width: int,
        height: int,
        title: str,
        subtitle: str,
        step_fraction: float,
    ) -> Image.Image:
        r = int(28 + 80 * step_fraction)
        g = int(42 + 95 * (1.0 - step_fraction))
        b = int(88 + 110 * math.sin(step_fraction * math.pi))
        img = Image.new("RGB", (width, height), color=(r, g, b))
        draw = ImageDraw.Draw(img)
        draw.rectangle([12, 12, width - 12, height - 12], outline=(220, 235, 255), width=2)
        draw.text((24, 24), title, fill=(255, 255, 255))
        draw.text((24, 52), subtitle[:110], fill=(210, 230, 250))
        return img

    def execute(
        self,
        ctx: JobContext,
        report: ProgressReporter,
        accel_config: AccelerationConfig,
    ) -> list[Path]:
        spec = FEATURES[ctx.feature_id]
        steps = int(ctx.payload.get("steps", spec.default_steps))
        plan = resolve_acceleration_plan(
            accel_config,
            self.hardware,
            is_distilled_flash=spec.is_distilled_flash,
            execution_tier=ctx.execution_tier,
            num_steps=steps,
        )
        delay = float(ctx.payload.get("mock_step_delay_s", self.settings.mock_step_delay_s))

        # 阶段 1：使用 Pinned 共享 Qwen3-VL 编码提示词与参考素材
        report(
            JobStage.ENCODE,
            0,
            max(steps, 1),
            f"正在使用共享 Qwen3-VL 编码提示词（{plan.text_encoder_quant.value}）",
        )
        if delay > 0:
            time.sleep(delay)
        if ctx.cancel_event.is_set():
            return []

        # 阶段 2：主干 DiT 去噪循环
        for step in range(1, max(steps, 1) + 1):
            if ctx.cancel_event.is_set():
                return []
            report(
                JobStage.DENOISE,
                step,
                max(steps, 1),
                (
                    f"正在去噪 {step}/{steps} 步 | attn={plan.attention_backend.value} "
                    f"| offload={plan.offload_engine.value} | tier={ctx.execution_tier.value}"
                ),
            )
            if delay > 0:
                time.sleep(delay)

        if ctx.cancel_event.is_set():
            return []

        # 阶段 3：VAE 解码并输出至 job_id 隔离目录
        uses_fast_vae = plan.h3_video_vae_mode != H3VideoVaeMode.STOCK_36L
        vae_label = (
            f"快速视频 VAE ({plan.h3_video_vae_mode.value})" if uses_fast_vae else "标准 36L VAE"
        )
        report(JobStage.DECODE, max(steps, 1), max(steps, 1), f"正在通过 {vae_label} 输出...")
        prompt = str(ctx.payload.get("prompt", ""))
        lora_count = len(ctx.payload.get("loras", ()))
        lora_tag = f" | LoRAx{lora_count}" if lora_count else ""
        ctx.output_dir.mkdir(parents=True, exist_ok=True)

        if spec.modality == FeatureModality.IMAGE:
            w = align_dimension(min(int(ctx.payload.get("width", 1024)), 1024))
            h = align_dimension(min(int(ctx.payload.get("height", 1024)), 1024))
            ref_count = len(ctx.payload.get("reference_image_paths", ()))
            has_mask = bool(ctx.payload.get("mask_image_path"))
            mask_tag = "+Mask" if has_mask else ""
            transparent = bool(ctx.payload.get("transparent_background", False))
            bboxes = ctx.payload.get("bounding_boxes", ())
            png_meta = build_artifact_metadata(
                job_id=ctx.job_id,
                feature_id=ctx.feature_id.value,
                payload=ctx.payload,
            )

            if ctx.feature_id in (FeatureId.IMAGE_QWEN_21, FeatureId.IMAGE_QWEN_21_TURBO):
                qwen_name = (
                    "Qwen-Image 2.1 Turbo"
                    if ctx.feature_id == FeatureId.IMAGE_QWEN_21_TURBO
                    else "Qwen-Image 2.1"
                )
                layer_mode = str(ctx.payload.get("qwen_layer_mode", "none"))
                out_png = ctx.output_dir / "output.png"
                if transparent:
                    rgba = Image.new("RGBA", (w, h), color=(0, 0, 0, 0))
                    draw = ImageDraw.Draw(rgba)
                    pad_x = max(24, w // 6)
                    pad_y = max(24, h // 6)
                    draw.rounded_rectangle(
                        [pad_x, pad_y, w - pad_x, h - pad_y],
                        radius=28,
                        fill=(56, 132, 244, 245),
                        outline=(255, 255, 255, 255),
                        width=4,
                    )
                    draw.text(
                        (pad_x + 20, pad_y + 24),
                        f"{qwen_name} RGBA ({layer_mode}{mask_tag}){lora_tag}",
                        fill=(255, 255, 255, 255),
                    )
                    draw.text(
                        (pad_x + 20, pad_y + 52),
                        f"job={ctx.job_id} | refs={ref_count}",
                        fill=(220, 240, 255, 255),
                    )
                    poster_text = str(ctx.payload.get("poster_text", "")).strip()
                    sub = poster_text or prompt
                    draw.text((pad_x + 20, pad_y + 84), sub[:60], fill=(255, 250, 210, 255))
                    save_png_with_metadata(rgba, out_png, png_meta)
                    return [out_png]

                mode_label = (
                    f"{qwen_name} Edit({ref_count} refs{mask_tag}){lora_tag}"
                    if ref_count
                    else f"{qwen_name} ({layer_mode}){lora_tag}"
                )
                img = self._render_frame(
                    width=w,
                    height=h,
                    title=f"{mode_label} | job={ctx.job_id}",
                    subtitle=f"prompt={prompt}",
                    step_fraction=0.45,
                )
                save_png_with_metadata(img, out_png, png_meta)
                return [out_png]

            if ctx.feature_id == FeatureId.IMAGE_FLUX3_KLEIN:
                box_tag = f" | BBoxx{len(bboxes)}" if bboxes else ""
                mode_label = f"FLUX.3 Klein ({ref_count} refs){box_tag}{lora_tag}"
                img = self._render_frame(
                    width=w,
                    height=h,
                    title=f"{mode_label} | job={ctx.job_id}",
                    subtitle=f"prompt={prompt}",
                    step_fraction=0.78,
                )
                if bboxes:
                    draw = ImageDraw.Draw(img)
                    palette = [
                        (59, 130, 246),
                        (16, 185, 129),
                        (245, 158, 11),
                        (236, 72, 153),
                    ]
                    for idx, box in enumerate(bboxes):
                        coords = box.get("bbox", (100, 100, 900, 900))
                        ymin, xmin, ymax, xmax = (int(c) for c in coords)
                        x0 = int(xmin * w / 1000)
                        y0 = int(ymin * h / 1000)
                        x1 = int(xmax * w / 1000)
                        y1 = int(ymax * h / 1000)
                        color = palette[idx % len(palette)]
                        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
                        label_txt = f"{box.get('id', f'R{idx + 1}')}:{box.get('action', 'place')}"
                        draw.text((x0 + 6, y0 + 6), label_txt, fill=(255, 255, 255))
                out_png = ctx.output_dir / "output.png"
                save_png_with_metadata(img, out_png, png_meta)
                return [out_png]

            if ref_count:
                mode_label = f"H3-Image Edit ({ref_count} refs{mask_tag}){lora_tag}"
            else:
                mode_label = f"H3-Image T2I{lora_tag}"
            img = self._render_frame(
                width=w,
                height=h,
                title=f"{mode_label} | job={ctx.job_id}",
                subtitle=f"prompt={prompt}",
                step_fraction=0.65,
            )
            out_png = ctx.output_dir / "output.png"
            save_png_with_metadata(img, out_png, png_meta)
            return [out_png]

        # 视频封装（H3 24fps + 32kHz 立体声 / Wan 2.2 16fps 无声）
        is_wan22 = ctx.feature_id in (
            FeatureId.VIDEO_WAN22_T2V_A14B,
            FeatureId.VIDEO_WAN22_I2V_A14B,
        )
        fps = spec.native_fps
        report(
            JobStage.MUX,
            max(steps, 1),
            max(steps, 1),
            (
                f"正在封装 Wan 2.2 {fps}fps 视频..."
                if is_wan22
                else "正在混流 24fps 视频与 32kHz 立体声..."
            ),
        )
        duration_sec = float(ctx.payload.get("duration_sec", 5.0))
        num_frames = (
            align_wan_num_frames(duration_sec, fps=fps)
            if is_wan22
            else align_h3_num_frames(duration_sec)
        )
        tags: list[str] = []
        if ctx.payload.get("lip_sync_mode"):
            tags.append("LipSync")
        if ctx.payload.get("upscale_source_video_path"):
            tags.append(f"Upscale({ctx.payload.get('denoise_strength', 0.35)})")
        if lora_count:
            tags.append(f"LoRAx{lora_count}")
        if uses_fast_vae and not is_wan22:
            tags.append(f"FastVAE({plan.h3_video_vae_mode.value})")
        extra_tag = f" | {' '.join(tags)}" if tags else ""
        preview_frames = [
            self._render_frame(
                width=320,
                height=192,
                title=f"{ctx.feature_id.value}{extra_tag} | f={i + 1}/{num_frames}",
                subtitle=prompt or f"job={ctx.job_id}",
                step_fraction=i / 7.0,
            )
            for i in range(8)
        ]
        out_mp4 = ctx.output_dir / "output.mp4"
        generate_audio = bool(ctx.payload.get("generate_audio", True)) and spec.supports_audio
        audio_marker: Any | None = None
        meta_parts = [
            f"generate_audio={generate_audio}",
            f"job={ctx.job_id}",
            f"feature={ctx.feature_id.value}",
            f"frames={num_frames}",
            f"fps={fps}",
            f"h3_vae={plan.h3_video_vae_mode.value}",
        ]
        if ctx.payload.get("lip_sync_mode"):
            meta_parts.append("lip_sync=1")
        if ctx.payload.get("upscale_source_video_path"):
            meta_parts.append("upscale=1")
        if lora_count:
            meta_parts.append(f"loras={lora_count}")
        mux_video_and_audio_mp4(
            preview_frames,
            audio_marker,
            32000,
            out_mp4,
            fps=fps,
            metadata_tag=";".join(meta_parts),
            allow_mock=True,
        )
        out_thumb = ctx.output_dir / "thumb.webp"
        save_thumbnail_webp(preview_frames[0], out_thumb)
        return [out_mp4, out_thumb]
