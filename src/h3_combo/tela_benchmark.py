"""独立进程内共享的 Tela 引擎装载、单条推理与组合测试（纯 Tela · Ideogram 4.6 + pi-H3 1.5）。"""

from __future__ import annotations

import base64
import ctypes as ct
import hashlib
import importlib
import io
import math
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageChops, ImageFilter

from h3_combo import tela_assets as assets
from h3_combo.benchmark import _inspect
from h3_combo.benchmark_recipes import ImageRecipe, TelaAttention, VideoRecipe
from h3_combo.pipelines.media_io import (
    DecodedReferenceAudio,
    DecodedReferenceVideo,
    align_h3_num_frames,
    decode_reference_audio_for_tela,
    decode_reference_video_for_tela,
    mux_video_and_audio_mp4,
)
from h3_combo.tela_native import (
    STAGE_DECODE_START,
    STAGE_ENCODE_START,
    STAGE_SAMPLE_START,
    STAGE_STEP_X0,
    AudioRef,
    Inputs,
    Outputs,
    Picture,
    PreviewFrame,
    ProgressEventCallback,
    Video,
    cancel_engine,
    free_vram,
    load_library,
    open_engine,
    render,
    set_options,
)

PIKA_FLEX_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
VIGGLE_SWAP_KNOTS = "1.0,0.990476,0.965243,0.923077,0.8,0.631579,0.0"
VIGGLE_EDIT_KNOTS = "1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0"
AudioModeOption = Literal["generate", "forced", "none"]


@dataclass(frozen=True)
class NativeCase:
    width: int
    height: int
    steps: int
    checkpoint: assets.Weight
    adapter: assets.Weight | None
    attention: TelaAttention = "dense"
    spectral: bool = False
    text_encoder: assets.Weight = assets.TEXT
    video_decoder: assets.Weight = assets.VIDEO
    host_refiner: bool = False
    relay_x2: bool = False
    image_decoder: assets.Weight = assets.OSTRIS
    large_canvas: bool = False
    clean_flat: bool = False
    duration_sec: float = 5.0
    generate_audio: bool = True
    audio_mode: AudioModeOption = "generate"
    first_frame_path: str | None = None
    last_frame_path: str | None = None
    use_piflow: bool = False
    use_pika_knots: bool = False
    is_dwd: bool = False
    is_viggle_remake: bool = False
    remake_pins: str | None = None
    snapback: bool = True
    preview: bool = False

    @property
    def is_ideogram(self) -> bool:
        return self.checkpoint == assets.IDEOGRAM_DIT

    @property
    def is_image(self) -> bool:
        return self.checkpoint in (assets.IMAGE, assets.IMAGE_INT4, assets.IDEOGRAM_DIT)

    @property
    def is_ref2va(self) -> bool:
        return self.checkpoint in (
            assets.REF2VA_INT8,
            assets.REF2VA_INT4,
            assets.REF2VA_SINGULARITY_V3,
            assets.VIGGLE_SWAP_INT4,
            assets.VIGGLE_EDIT_INT4,
        )

    @property
    def uses_branch_lora(self) -> bool:
        if self.is_image or self.is_dwd or self.is_viggle_remake or self.adapter is None:
            return False
        return not self.use_piflow

    @property
    def needs_video_encoder(self) -> bool:
        return (
            self.is_ref2va or self.first_frame_path is not None or self.last_frame_path is not None
        )

    @property
    def effective_audio_mode(self) -> AudioModeOption:
        if self.is_image:
            return "none"
        if not self.generate_audio and self.audio_mode == "generate":
            return "none"
        return self.audio_mode

    def generation_size(self) -> tuple[int, int]:
        if self.width <= 0 or self.height <= 0:
            return 0, 0
        if self.relay_x2:
            return self.width // 2, self.height // 2
        if self.is_ideogram or not self.large_canvas or self.width * self.height >= 2048**2:
            return self.width, self.height
        # 先等比放大再对齐视觉 token。极宽/长图仍遵守项目的单边上限。
        scale = min(2048 / math.sqrt(self.width * self.height), 4736 / max(self.width, self.height))
        return math.ceil(self.width * scale / 32) * 32, math.ceil(self.height * scale / 32) * 32

    @classmethod
    def from_image(
        cls,
        recipe: ImageRecipe,
        width: int,
        height: int,
        *,
        steps: int | None = None,
        preview: bool = False,
    ) -> NativeCase:
        if recipe.model == "ideogram-4.6":
            eff_steps = steps if steps is not None else recipe.steps
            return cls(
                width=width,
                height=height,
                steps=eff_steps,
                checkpoint=assets.IDEOGRAM_DIT,
                adapter=None,
                attention="dense",
                spectral=False,
                text_encoder=assets.IDEOGRAM_TEXT,
                image_decoder=assets.IDEOGRAM_VAE,
                large_canvas=False,
                clean_flat=False,
                generate_audio=False,
                snapback=recipe.snapback == "on",
                preview=preview,
            )
        return cls(
            width=width,
            height=height,
            steps=6,
            checkpoint=assets.IMAGE_INT4 if recipe.model == "tela-image-w4a8" else assets.IMAGE,
            adapter=None,
            attention=recipe.attention,
            image_decoder=assets.IMAGE_VAE if recipe.decoder == "h3-image-fp16" else assets.OSTRIS,
            large_canvas=recipe.canvas == "min-4mp",
            clean_flat=recipe.cleanup == "flat",
            spectral=recipe.spectral == "on",
            text_encoder=assets.TEXT_INT4 if recipe.encoder == "text-w4a8" else assets.TEXT,
            generate_audio=False,
            preview=preview,
        )

    @classmethod
    def from_recipe(
        cls,
        recipe: VideoRecipe,
        resolution: str | tuple[int, int],
        *,
        duration_sec: float = 5.0,
        generate_audio: bool = True,
        audio_mode: AudioModeOption | None = None,
        first_frame_path: str | None = None,
        last_frame_path: str | None = None,
        remake_pins: str | None = None,
        steps: int | None = None,
        preview: bool = False,
    ) -> NativeCase:
        if isinstance(resolution, tuple):
            width, height = resolution
            if recipe.upscaler == "relayvsr-x2" and (
                width % 64 != 0 or height % 64 != 0 or width < 512 or height < 512
            ):
                raise ValueError("RelayVSR ×2 需要宽高均为 64 的倍数且不小于 512px")
        else:
            recipe.validate_resolution(resolution)
            width, height = {"480p": (832, 480), "720p": (1280, 768)}[resolution]

        checkpoint = {
            "tela-int8": assets.INT8,
            "tela-w4a8": assets.INT4,
            "tela-ref2va-int8": assets.REF2VA_INT8,
            "tela-ref2va-w4a8": assets.REF2VA_INT4,
            "tela-ref2va-singularity-v3": assets.REF2VA_SINGULARITY_V3,
            "tela-viggle-swap-w4a8": assets.VIGGLE_SWAP_INT4,
            "tela-viggle-edit-w4a8": assets.VIGGLE_EDIT_INT4,
        }[recipe.model]
        is_piflow = recipe.sampler in ("piflow2", "piflow4")
        is_dwd = recipe.decoder == "dwd"
        is_viggle = recipe.model in ("tela-viggle-swap-w4a8", "tela-viggle-edit-w4a8")
        if recipe.model == "tela-w4a8" and is_piflow:
            raise ValueError(
                "W4A8 INT4 基座不支持含 DiT 权重覆写层的 π-H3 1.5 适配器（需 INT8 :fold），"
                "请改用 AnyFlow 2.0 / Turbo 4 步，或切换为 INT8 基座。"
            )
        if (first_frame_path or last_frame_path) and is_dwd:
            raise ValueError("首尾帧图生视频不支持 DWD 免解码，请切换为 Video VAE（高质量档）。")

        adapter: assets.Weight | None
        if is_viggle:
            adapter = None
        elif recipe.model in (
            "tela-ref2va-int8",
            "tela-ref2va-w4a8",
            "tela-ref2va-singularity-v3",
        ):
            adapter = {
                "anyflow4": assets.ANYFLOW_REF2VA,
                "pika6": assets.PIKA_FLEX,
            }[recipe.sampler]
        elif is_piflow:
            if is_dwd:
                adapter = assets.DWD[2 if recipe.sampler == "piflow2" else 4]
            else:
                adapter = assets.PI_VAE[2 if recipe.sampler == "piflow2" else 4]
        else:
            adapter = {
                "anyflow4": assets.ANYFLOW,
                "anyflow6": assets.ANYFLOW,
                "turbo4": assets.TURBO,
            }[recipe.sampler]

        eff_steps = 6 if is_viggle else (steps if steps is not None else recipe.steps)
        use_pika_knots = recipe.sampler == "pika6" and eff_steps == 6
        resolved_audio: AudioModeOption = (
            audio_mode
            if audio_mode is not None
            else ("forced" if is_viggle else ("generate" if generate_audio else "none"))
        )
        return cls(
            width=width,
            height=height,
            steps=eff_steps,
            checkpoint=checkpoint,
            adapter=adapter,
            attention=recipe.attention,
            spectral=False if is_viggle else recipe.spectral == "on",
            text_encoder=assets.TEXT_INT4 if recipe.encoder == "text-w4a8" else assets.TEXT,
            video_decoder=assets.VIDEO_FP16 if recipe.decoder == "vae-fp16" else assets.VIDEO,
            host_refiner=recipe.refiner == "host",
            relay_x2=recipe.upscaler == "relayvsr-x2",
            duration_sec=duration_sec,
            generate_audio=resolved_audio != "none",
            audio_mode=resolved_audio,
            first_frame_path=first_frame_path,
            last_frame_path=last_frame_path,
            use_piflow=is_piflow,
            use_pika_knots=use_pika_knots,
            is_dwd=is_dwd,
            is_viggle_remake=is_viggle,
            remake_pins=(remake_pins.strip() or None) if remake_pins else None,
            preview=preview,
        )

    def weights(self) -> list[tuple[str, assets.Weight]]:
        files: list[tuple[str, assets.Weight]] = [
            ("diffusion_models", self.checkpoint),
            ("text_encoders", self.text_encoder),
        ]
        if self.adapter is not None:
            files.append(("loras", self.adapter))
        if self.is_image:
            files.append(("vae", self.image_decoder))
        else:
            if self.effective_audio_mode != "none":
                files.append(("vae", assets.AUDIO))
            if not self.is_dwd:
                files.append(("vae", self.video_decoder))
            # VIDEO_FP16 仅含解码器；首尾帧图生或 Ref2VA 编码参考图/视频时必须挂载完整 Video VAE
            if self.needs_video_encoder and (self.is_dwd or self.video_decoder != assets.VIDEO):
                files.append(("vae", assets.VIDEO))
            if self.relay_x2:
                files.extend([("diffusion_models", assets.RELAY_DIT), ("vae", assets.RELAY_VAE)])
        if self.preview and not self.is_ideogram:
            files.append(("vae_approx", assets.TAEH3))
        return files

    def options(self) -> list[str]:
        preview_opt = "preview=on" if self.preview else "preview=off"
        if self.is_ideogram:
            return [
                f"checkpoint={self.checkpoint.name}",
                "quant=dit=int8",
                "quant=text=int8",
                f"text-encoder={self.text_encoder.name}",
                f"vae={self.image_decoder.name}",
                f"steps={self.steps}",
                "sampler=euler",
                preview_opt,
                "one-shot=off",
                f"snapback={'on' if self.snapback else 'off'}",
            ]

        int4 = self.checkpoint in (
            assets.INT4,
            assets.REF2VA_INT4,
            assets.IMAGE_INT4,
            assets.VIGGLE_SWAP_INT4,
            assets.VIGGLE_EDIT_INT4,
        )
        opts = [
            f"checkpoint={self.checkpoint.name}",
            "quant=dit=w4a8" if int4 else "quant=dit=int8",
            "quant=text=w4a8" if self.text_encoder == assets.TEXT_INT4 else "quant=text=int8",
            f"text-encoder={self.text_encoder.name}",
            preview_opt,
            "spark=off" if self.attention == "dense" else "spark=on",
            "spectral=on" if self.spectral else "spectral=off",
            "one-shot=off",
        ]
        if self.checkpoint in (assets.IMAGE, assets.IMAGE_INT4):
            # Tela 仅在未指定 steps/knots 时采用权重内的六步 PDD 时间表。
            if self.attention == "spark":
                opts.append("spark-min-rows=0")
            return [
                *opts,
                "audio=none",
                "lora=none",
                "sampler=euler",
                f"image-vae={self.image_decoder.name}",
            ]

        if self.is_viggle_remake:
            knots = (
                VIGGLE_EDIT_KNOTS
                if self.checkpoint == assets.VIGGLE_EDIT_INT4
                else VIGGLE_SWAP_KNOTS
            )
            remake_opts = [
                *opts,
                "remake=on",
                "lora=none",
                "sampler=euler",
                "cfg=1.0",
                f"knots={knots}",
                f"audio={self.effective_audio_mode}",
                "megapixels=0.38",
                "keyframe-until=0.9",
            ]
            if self.remake_pins:
                remake_opts.append(f"pins={self.remake_pins}")
            if self.video_decoder == assets.VIDEO_FP16:
                remake_opts.append("quant=vae-video-dec=fp16")
            if self.host_refiner:
                remake_opts.append("refiner-residency=host")
            return remake_opts

        audio_opt = f"audio={self.effective_audio_mode}"
        if self.use_pika_knots:
            opts.extend([f"knots={PIKA_FLEX_KNOTS}", audio_opt])
        else:
            opts.extend([f"steps={self.steps}", "shift=12/3", audio_opt])
        if self.first_frame_path:
            opts.append(f"first-frame={self.first_frame_path}")
        if self.last_frame_path:
            opts.append(f"last-frame={self.last_frame_path}")
        # RelayVSR ×2 双引擎共享 L4 22.5 GiB 显存：对 DWD 与 Video VAE 统一加 16 GiB 预算护栏
        if self.relay_x2:
            opts.extend(["spark-min-rows=0", "vram-budget=16gb"])
        if self.attention == "spark-full":
            opts.extend(["spark-warmup=0", "spark-topk=0.2"])
        if self.is_dwd:
            assert self.adapter is not None
            return [
                *opts,
                "lora=none",
                "sampler=piflow",
                f"dwd-adapter={self.adapter.name}",
            ]

        if self.video_decoder == assets.VIDEO_FP16:
            opts.append("quant=vae-video-dec=fp16")
        if self.host_refiner:
            opts.append("refiner-residency=host")
        assert self.adapter is not None
        # pi-H3 1.5 含 DiT 权重覆盖层，INT8 必须 :fold；纯低秩 LoRA（AnyFlow / Pika / Turbo）
        # 使用 :branch 跳过 20 GiB 反量化+重量化，切 LoRA 时走 WeightAction::rebranch。
        mode = "branch" if self.uses_branch_lora else "fold"
        sampler = "piflow" if self.use_piflow else "euler"
        return [*opts, f"sampler={sampler}", f"lora={self.adapter.name}:1.0:{mode}"]


CASES = {
    "C": NativeCase(832, 480, 4, assets.INT8, assets.TURBO),
    "D": NativeCase(832, 480, 4, assets.INT4, assets.TURBO),
    "E0": NativeCase(1280, 768, 6, assets.INT8, assets.ANYFLOW),
    "E": NativeCase(1280, 768, 6, assets.INT8, assets.ANYFLOW, attention="spark"),
    "S": NativeCase(
        1280, 768, 4, assets.INT8, assets.ANYFLOW, attention="spark", text_encoder=assets.TEXT_INT4
    ),
    "F": NativeCase(1280, 768, 6, assets.INT8, assets.ANYFLOW, attention="spark", spectral=True),
    "G": NativeCase(832, 480, 2, assets.INT8, assets.DWD[2], use_piflow=True, is_dwd=True),
    "H": NativeCase(832, 480, 4, assets.INT8, assets.DWD[4], use_piflow=True, is_dwd=True),
    "P4": NativeCase(
        1280,
        768,
        4,
        assets.INT8,
        assets.PI_VAE[4],
        text_encoder=assets.TEXT_INT4,
        video_decoder=assets.VIDEO_FP16,
        use_piflow=True,
        is_dwd=False,
    ),
    "I": NativeCase(1024, 1024, 6, assets.IMAGE, None, generate_audio=False),
    "ID": NativeCase.from_image(
        ImageRecipe(
            model="ideogram-4.6",
            encoder="qwen3vl-8b-int8",
            attention="dense",
            spectral="off",
            decoder="flux2-vae",
            canvas="native",
            cleanup="raw",
            steps=12,
            snapback="on",
        ),
        1024,
        1024,
    ),
}


def _metrics(out: Outputs, steps: int) -> dict[str, Any]:
    if out.steps != steps or not out.step_ms:
        raise ValueError(f"Tela 未返回完整逐步计时，预期 {steps} 步，返回 {out.steps} 步")
    times = list(out.step_ms[:steps])
    stages = {
        "encode": out.encode_ms,
        "pack": out.pack_ms,
        "restore": out.restore_ms,
        "dit": out.sample_ms,
        "decode": out.decode_ms,
    }
    if (
        not out.sample_ms
        or not sum(times)
        or any(not math.isfinite(v) or v < 0 for v in [*stages.values(), *times])
    ):
        raise ValueError("Tela 去噪计时无效")
    return {
        "engine": "tela",
        "stage_wall_s": {k: round(v / 1000, 6) for k, v in stages.items()},
        "step_s": [round(t / 1000, 6) for t in times],
        "cache_hit": bool(out.cache_hit),
        "tela_peak_gib": round(out.peak_bytes / 2**30, 3),
    }


def _check_rgb(out: Outputs, inputs: Inputs, scale: int) -> None:
    if not out.rgb or out.width <= 0 or out.height <= 0 or out.frames <= 0:
        raise ValueError("Tela RGB 输出为空或帧数与请求不符")
    if inputs.frames > 0 and out.frames != inputs.frames:
        raise ValueError("Tela RGB 输出为空或帧数与请求不符")
    if (
        inputs.width > 0
        and inputs.height > 0
        and (out.width, out.height) != (inputs.width * scale, inputs.height * scale)
    ):
        raise ValueError("Tela RGB 输出分辨率与请求不符")


def _clean_flat_areas(image: Image.Image) -> Image.Image:
    """仅在低对比区域抑制解码颗粒。以 RGB 最大偏差保护彩色细线和边缘。"""
    delta = ImageChops.difference(image, image.filter(ImageFilter.BoxBlur(4)))
    red, green, blue = delta.split()
    peak = ImageChops.lighter(red, ImageChops.lighter(green, blue))
    contrast = peak.filter(ImageFilter.BoxBlur(2))
    mask = contrast.point([max(0, min(192, (6 - x) * 64)) for x in range(256)])
    mask = mask.filter(ImageFilter.BoxBlur(1))
    mask = ImageChops.darker(
        mask, peak.point([max(0, min(192, (12 - x) * 48)) for x in range(256)])
    )
    return Image.composite(image.filter(ImageFilter.GaussianBlur(1.35)), image, mask)


def _write_media(
    out: Outputs,
    inputs: Inputs,
    path: Path,
    *,
    scale: int = 1,
    image_size: tuple[int, int] | None = None,
    clean_flat: bool = False,
    expect_audio: bool = True,
    forced_audio: bool = False,
) -> tuple[int, int]:
    _check_rgb(out, inputs, scale)
    size = (out.width, out.height)
    stride = out.width * out.height * 3
    frames = [
        Image.frombytes("RGB", size, ct.string_at(out.rgb + i * stride, stride))
        for i in range(out.frames)
    ]
    if out.frames == 1:
        image = frames[0]
        if image_size and image_size[0] > 0 and image_size[1] > 0 and image_size != size:
            image = image.resize(image_size, Image.Resampling.LANCZOS)
        if clean_flat:
            image = _clean_flat_areas(image)
        image.save(path, "PNG")
        return image.size

    pcm: Any = None
    rate = 32000
    if expect_audio:
        if forced_audio:
            if not out.audio or out.samples <= 0 or out.rate <= 0:
                raise ValueError(f"Tela 保留音轨采样异常 {out.samples} / {out.rate} Hz")
        elif (
            not out.audio
            or out.rate != 32000
            or abs(out.samples / out.rate - out.frames / 24) > 0.25
        ):
            raise ValueError(f"Tela 音频采样异常 {out.samples} / {out.rate} Hz")
        np = importlib.import_module("numpy")
        pcm = np.frombuffer(ct.string_at(out.audio, out.samples * 8), dtype=np.float32).reshape(
            -1, 2
        )
        if not np.isfinite(pcm).all():
            raise ValueError("Tela 音频存在无效采样")
        rate = out.rate
    mux_video_and_audio_mp4(frames, pcm, rate, path)
    return size


def _load_picture_buffers(
    reference_paths: tuple[Path, ...],
    *,
    megapixels: float = 0.0,
) -> tuple[list[bytes], Any]:
    """将多张参考图片读取为 RGB24 连续字节并组装为 ctypes Picture 数组。"""
    buffers: list[bytes] = []
    pics: list[Picture] = []
    for ref_path in reference_paths:
        with Image.open(ref_path) as raw:
            rgb = raw.convert("RGB")
            w, h = rgb.size
            data = rgb.tobytes()
        buffers.append(data)
        pics.append(
            Picture(
                rgb=ct.cast(ct.c_char_p(data), ct.c_void_p),
                width=w,
                height=h,
                megapixels=megapixels,
                window_mask=0,
            )
        )
    array_type = Picture * len(pics)
    return buffers, array_type(*pics)


def _load_video_buffers(
    decoded_videos: tuple[DecodedReferenceVideo, ...],
    *,
    megapixels: float = 0.0,
) -> tuple[list[bytes], Any]:
    """将已解码的参考视频列表组装为 ctypes Video 数组，并保持底层字节缓冲存活。"""
    keep_alive: list[bytes] = []
    items: list[Video] = []
    for dv in decoded_videos:
        keep_alive.append(dv.rgb_bytes)
        audio_ptr: Any = None
        audio_samples = 0
        audio_rate = 0
        audio_channels = 0
        if dv.audio_bytes and dv.audio_samples > 0:
            keep_alive.append(dv.audio_bytes)
            audio_ptr = ct.cast(ct.c_char_p(dv.audio_bytes), ct.c_void_p)
            audio_samples = dv.audio_samples
            audio_rate = dv.audio_rate
            audio_channels = dv.audio_channels
        items.append(
            Video(
                rgb=ct.cast(ct.c_char_p(dv.rgb_bytes), ct.c_void_p),
                frames=dv.frames,
                width=dv.width,
                height=dv.height,
                fps=dv.fps,
                megapixels=megapixels,
                audio=audio_ptr,
                audio_samples=audio_samples,
                audio_rate=audio_rate,
                audio_channels=audio_channels,
                window_mask=0,
            )
        )
    array_type = Video * len(items)
    return keep_alive, array_type(*items)


def _load_audio_buffers(
    decoded_audios: tuple[DecodedReferenceAudio, ...],
) -> tuple[list[bytes], Any]:
    """将已解码的独立参考音频列表组装为 ctypes AudioRef 数组（<Audio 1..4>）。"""
    keep_alive: list[bytes] = []
    items: list[AudioRef] = []
    for da in decoded_audios:
        keep_alive.append(da.pcm_bytes)
        items.append(
            AudioRef(
                pcm=ct.cast(ct.c_char_p(da.pcm_bytes), ct.c_void_p),
                samples=da.samples,
                rate=da.rate,
                channels=da.channels,
            )
        )
    array_type = AudioRef * len(items)
    return keep_alive, array_type(*items)


Progress = Callable[[str, float | None], None]
StepProgress = Callable[[str, float | None, int | None, str | None], None]


def encode_preview_data_url(
    rgb_bytes: bytes,
    width: int,
    height: int,
    *,
    max_side: int = 320,
) -> str | None:
    """将 Tela STAGE_STEP_X0 拷贝出的 RGB24 中间草图编码为轻量 WebP/JPEG data URL（≤320px）。"""
    if width <= 0 or height <= 0 or len(rgb_bytes) < width * height * 3:
        return None
    with suppress(Exception):
        img = Image.frombytes("RGB", (width, height), rgb_bytes[: width * height * 3])
        if max(width, height) > max_side:
            scale = max_side / max(width, height)
            img = img.resize(
                (max(16, round(width * scale)), max(16, round(height * scale))),
                Image.Resampling.BILINEAR,
            )
        buf = io.BytesIO()
        try:
            img.save(buf, format="WEBP", quality=72, method=0)
            mime = "image/webp"
        except Exception:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            mime = "image/jpeg"
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    return None


@dataclass(frozen=True)
class NativeEngine:
    lib: ct.CDLL
    handle: int
    case: NativeCase
    frames: int
    relay_handle: int | None = None
    models: Path | None = None
    tokenizer: Path | None = None
    encode_cache: bool = False
    preload_codecs: bool = False
    active_options: tuple[str, ...] = ()

    def build_options(self, case: NativeCase) -> list[str]:
        opts = [
            *case.options(),
            "encode-cache=on" if self.encode_cache else "encode-cache=off",
        ]
        if self.preload_codecs:
            opts.append("preload-codecs=on")
        return opts

    def reconfigure(
        self,
        next_case: NativeCase,
        progress: Progress,
        *,
        hf_token: str | None = None,
    ) -> tuple[NativeEngine, list[str], float, float]:
        """原地热切换引擎选项：若选项完全相同耗时 0s；否则调用 tela_set 保留未变权重。"""
        next_frames = 1 if next_case.is_image else align_h3_num_frames(next_case.duration_sec)
        next_opts = self.build_options(next_case)
        if tuple(next_opts) == self.active_options:
            updated = NativeEngine(
                lib=self.lib,
                handle=self.handle,
                case=next_case,
                frames=next_frames,
                relay_handle=self.relay_handle,
                models=self.models,
                tokenizer=self.tokenizer,
                encode_cache=self.encode_cache,
                preload_codecs=self.preload_codecs,
                active_options=self.active_options,
            )
            return updated, next_opts, 0.0, 0.0

        assert self.models is not None and self.tokenizer is not None
        fetch_start = time.monotonic()
        assets.prepare_weights(self.models, next_case.weights(), [], progress, hf_token=hf_token)
        fetch_s = round(time.monotonic() - fetch_start, 3)

        ckpt_changed = next_case.checkpoint != self.case.checkpoint
        adapter_changed = (
            next_case.adapter != self.case.adapter or next_case.is_dwd != self.case.is_dwd
        )
        if ckpt_changed:
            progress(
                f"正在切换 DiT 主干（卸载旧主干并载入 {next_case.checkpoint.name}，复用编码器）…",
                None,
            )
        elif adapter_changed and next_case.uses_branch_lora and self.case.uses_branch_lora:
            progress("正在热切换 LoRA 分支适配器（同主干零重载，约 6s）…", None)
        elif adapter_changed:
            progress("正在同主干重新融合加速适配器…", None)
        else:
            progress("原地热切换参数（复用已驻留权重）", None)
        reconf_start = time.monotonic()
        full_opts = [
            "reset",
            f"models={self.models}",
            f"tokenizer={self.tokenizer}",
            *next_opts,
        ]
        set_options(self.lib, self.handle, full_opts)
        reconfigure_s = round(time.monotonic() - reconf_start, 3)
        updated = NativeEngine(
            lib=self.lib,
            handle=self.handle,
            case=next_case,
            frames=next_frames,
            relay_handle=self.relay_handle,
            models=self.models,
            tokenizer=self.tokenizer,
            encode_cache=self.encode_cache,
            preload_codecs=self.preload_codecs,
            active_options=tuple(next_opts),
        )
        return updated, next_opts, fetch_s, reconfigure_s

    def park_vram(self) -> tuple[bool, float]:
        """调用原生 tela_free_vram 将权重停泊至主机内存并释放全部显存。"""
        t0 = time.monotonic()
        ok = free_vram(self.lib, self.handle)
        return ok, round(time.monotonic() - t0, 3)

    def cancel(self) -> bool:
        """调用原生 tela_cancel 在当前去噪步边界优雅中止渲染并保留驻留显存权重。"""
        ok = cancel_engine(self.lib, self.handle)
        if self.relay_handle:
            ok = cancel_engine(self.lib, self.relay_handle) or ok
        return ok

    def generate(
        self,
        prompt: str,
        seed: int,
        path: Path,
        progress: Progress,
        variation_seed: int | None = None,
        variation_strength: int = 0,
        reference_paths: tuple[Path, ...] = (),
        reference_video_paths: tuple[Path, ...] = (),
        reference_audio_paths: tuple[Path, ...] = (),
        decoded_videos: tuple[DecodedReferenceVideo, ...] = (),
        decoded_audios: tuple[DecodedReferenceAudio, ...] = (),
        step_progress: StepProgress | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        case = self.case
        scale = 2 if case.relay_x2 else 1
        width, height = case.generation_size()
        if case.is_ideogram and 0 < variation_strength < 100:
            raise ValueError("Ideogram 4.6 仅支持 0%（锁定种子）或 100%（独立随机）")

        ref_buffers: list[bytes] = []
        ref_array: Any = None
        sheets_ptr: Any = None
        sheet_count = 0
        if reference_paths:
            ref_buffers, ref_array = _load_picture_buffers(reference_paths, megapixels=0.0)
            sheets_ptr = ct.cast(ref_array, ct.c_void_p)
            sheet_count = len(reference_paths)

        vid_buffers: list[bytes] = []
        vid_array: Any = None
        guides_ptr: Any = None
        guide_count = 0
        eff_decoded_videos = decoded_videos
        if not eff_decoded_videos and reference_video_paths:
            progress(f"正在解码 {len(reference_video_paths)} 段参考视频…", None)
            eff_decoded_videos = tuple(
                decode_reference_video_for_tela(vp) for vp in reference_video_paths
            )
        if eff_decoded_videos:
            vid_buffers, vid_array = _load_video_buffers(eff_decoded_videos, megapixels=0.0)
            guides_ptr = ct.cast(vid_array, ct.c_void_p)
            guide_count = len(eff_decoded_videos)

        aud_buffers: list[bytes] = []
        aud_array: Any = None
        audio_refs_ptr: Any = None
        audio_ref_count = 0
        eff_decoded_audios = decoded_audios
        if not eff_decoded_audios and reference_audio_paths:
            progress(f"正在解码 {len(reference_audio_paths)} 段参考音频…", None)
            eff_decoded_audios = tuple(
                decode_reference_audio_for_tela(ap) for ap in reference_audio_paths
            )
        if eff_decoded_audios:
            aud_buffers, aud_array = _load_audio_buffers(eff_decoded_audios)
            audio_refs_ptr = ct.cast(aud_array, ct.c_void_p)
            audio_ref_count = len(eff_decoded_audios)

        eff_width = 0 if (case.is_viggle_remake and guide_count > 0) else width
        eff_height = 0 if (case.is_viggle_remake and guide_count > 0) else height
        eff_frames = 0 if (case.is_viggle_remake and guide_count > 0) else self.frames
        inputs = Inputs(
            prompt=prompt.encode("utf-8"),
            width=eff_width,
            height=eff_height,
            frames=eff_frames,
            cfg=1.0,
            seed=variation_seed if variation_strength == 100 else seed,
            sheets=sheets_ptr,
            sheet_count=sheet_count,
            guides=guides_ptr,
            guide_count=guide_count,
            audio_refs=audio_refs_ptr,
            audio_ref_count=audio_ref_count,
        )
        size = (
            f"{inputs.width}×{inputs.height}"
            if inputs.width > 0
            else ("跟随源视频比例" if case.is_viggle_remake else "跟随参考图尺寸")
        )
        if case.relay_x2:
            size += f" → RelayVSR ×2 · {case.width}×{case.height}"
        elif inputs.width > 0 and (width, height) != (case.width, case.height):
            size += f" → 缩小至 {case.width}×{case.height}"
        if case.first_frame_path and case.last_frame_path:
            size += " · 首尾帧"
        elif case.first_frame_path:
            size += " · 首帧图生"
        if sheet_count:
            size += f" · {sheet_count} 参考图"
        if guide_count:
            size += f" · {guide_count} 参考视频"
        if audio_ref_count:
            size += f" · {audio_ref_count} 参考音频"
        progress(f"原生推理 · {case.steps} 步 · {size}", None)
        if 0 < variation_strength < 100 and variation_seed is None:
            raise ValueError("缺少变化种子")

        on_native_event: ProgressEventCallback | None = None
        if step_progress is not None:

            def _handle_event(
                stage: int,
                step_idx: int,
                total_steps: int,
                stage_ms: float,
                preview: PreviewFrame | None,
            ) -> None:
                denom = max(1, total_steps or case.steps)
                if stage == STAGE_ENCODE_START:
                    step_progress("正在编码提示词与参考素材…", 0.04, 0, None)
                elif stage == STAGE_SAMPLE_START:
                    step_progress(f"开始去噪 · 0/{denom} 步 · {size}", 0.08, 0, None)
                elif stage == STAGE_STEP_X0:
                    done = min(denom, max(1, step_idx + 1))
                    frac = 0.08 + 0.84 * (done / denom)
                    sec_hint = f"（{stage_ms / 1000:.1f}s）" if stage_ms > 0 else ""
                    preview_url = encode_preview_data_url(*preview) if preview is not None else None
                    step_progress(
                        f"去噪第 {done}/{denom} 步{sec_hint} · {size}", frac, done, preview_url
                    )
                elif stage == STAGE_DECODE_START:
                    step_progress("正在 VAE 解码输出…", 0.94, denom, None)

            on_native_event = _handle_event

        start = time.monotonic()
        if 0 < variation_strength < 100:
            if on_native_event is not None:
                out = render(
                    self.lib,
                    self.handle,
                    inputs,
                    variation_seed,
                    variation_strength,
                    on_progress=on_native_event,
                )
            else:
                out = render(self.lib, self.handle, inputs, variation_seed, variation_strength)
        else:
            if on_native_event is not None:
                out = render(self.lib, self.handle, inputs, on_progress=on_native_event)
            else:
                out = render(self.lib, self.handle, inputs)
        # 显式保持参考图、参考视频与参考音频 buffer 引用直到 render 结束
        del ref_buffers, ref_array, vid_buffers, vid_array, aud_buffers, aud_array
        rendered = time.monotonic()
        metrics = _metrics(out, case.steps)
        if case.relay_x2:
            if not self.relay_handle:
                raise RuntimeError("RelayVSR 引擎未就绪")
            _check_rgb(out, inputs, 1)
            progress(f"RelayVSR ×2 · 正在放大 {out.frames} 帧", None)
            guide = Inputs(
                guide=out.rgb,
                guide_shape=(out.frames, out.width, out.height),
                guide_fps=24.0,
                seed=inputs.seed,
            )
            relay_start = time.monotonic()
            scaled = render(self.lib, self.relay_handle, guide)
            relay_end = time.monotonic()
            relay = _metrics(scaled, 1)
            metrics["relayvsr"] = {
                "input": [inputs.width, inputs.height],
                "h3_s": round(rendered - start, 4),
                "switch_s": round(relay_start - rendered, 4),
                "upscale_s": round(relay_end - relay_start, 4),
                "dit_step_s": relay["step_s"][0],
                "stage_wall_s": relay["stage_wall_s"],
            }
            metrics["tela_peak_gib"] = max(metrics["tela_peak_gib"], relay["tela_peak_gib"])
            scaled.audio, scaled.rate, scaled.samples = out.audio, out.rate, out.samples
            out = scaled
            rendered = relay_end
        progress("正在封装成片", None)
        image_size = (case.width, case.height) if self.frames == 1 and case.width > 0 else None
        expect_audio = case.effective_audio_mode != "none"
        final_w, final_h = _write_media(
            out,
            inputs,
            path,
            scale=scale,
            image_size=image_size,
            clean_flat=case.clean_flat,
            expect_audio=expect_audio,
            forced_audio=case.effective_audio_mode == "forced",
        )
        end = time.monotonic()
        metrics.update(elapsed_s=round(end - start, 4), render_s=round(rendered - start, 4))
        image = self.frames == 1
        if image:
            metrics.update(
                generation_size=[width or final_w, height or final_h],
                schedule="ideogram-euler" if case.is_ideogram else "pdd",
                flat_denoise=case.clean_flat,
            )
        metrics["stage_wall_s"]["save" if image else "mux"] = round(end - rendered, 4)
        progress("正在校验成片", None)
        media = _inspect(
            path.read_bytes(),
            final_w,
            final_h,
            0 if image else 24,
            expected_frames=(
                None if image else (out.frames if case.is_viggle_remake else self.frames)
            ),
            expect_audio=expect_audio,
        )
        return metrics, media


@contextmanager
def native_session(
    binary: Path,
    models: Path,
    case: NativeCase,
    report: dict[str, Any],
    progress: Progress,
    check_idle: Callable[[], None] | None = None,
    *,
    hf_token: str | None = None,
) -> Iterator[NativeEngine]:
    image = case.is_image
    frames = 1 if image else align_h3_num_frames(case.duration_sec)
    body = {
        "width": case.width,
        "height": case.height,
        "frames": frames,
        "generate_audio": case.generate_audio and not image,
        "guidance_scale": 1.0,
        "steps": case.steps,
    }
    cache_test = report.get("prompt_mode") == "cache"
    preload_codecs = bool(report.get("preload_codecs", False))
    options = [*case.options(), "encode-cache=on" if cache_test else "encode-cache=off"]
    if preload_codecs:
        options.append("preload-codecs=on")
    report.update(options=options, request=body, weights=[])
    custom_cache = report.get("tela_cache_dir")
    if cache_test and custom_cache:
        cache = Path(custom_cache)
    elif cache_test:
        cache = models.parent / "tela-cache"
    else:
        cache = binary.parents[2] / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(TELA_OFFLINE="1", TELA_CACHE=str(cache))
    release = binary.parents[1]
    lib_path = (
        release / "lib/libtela.so"
        if case.is_ideogram
        else report.get("slerp_library", release / "lib/libtela.so")
    )
    lib = load_library(lib_path)
    tokenizer_path = release / "assets/qwen2-tokenizer"
    opts = [f"models={models}", f"tokenizer={tokenizer_path}", *options]
    start = time.monotonic()

    assets.prepare_weights(models, case.weights(), report["weights"], progress, hf_token=hf_token)
    report["fetch_s"] = round(time.monotonic() - start, 3)
    if check_idle:
        check_idle()
    progress("正在初始化 Tela 引擎", None)
    start = time.monotonic()
    relay_opts = ["upscaler=relayvsr-x2", "vram-budget=3gb", "one-shot=off"]
    if case.relay_x2:
        report["relay_options"] = relay_opts
    relay = open_engine(lib, [f"models={models}", *relay_opts]) if case.relay_x2 else nullcontext()
    with open_engine(lib, opts) as engine, relay as relay_handle:
        report["load_s"] = round(time.monotonic() - start, 3)
        print(f"Tela 就绪 {report['load_s']} 秒", flush=True)
        yield NativeEngine(
            lib,
            engine,
            case,
            frames,
            relay_handle,
            models=models,
            tokenizer=tokenizer_path,
            encode_cache=cache_test,
            preload_codecs=preload_codecs,
            active_options=tuple(options),
        )


def run_native(
    binary: Path,
    models: Path,
    report: dict[str, Any],
    folder: Path,
    runs: int,
    check_idle: Callable[[], None],
    checkpoint: Callable[[], None],
) -> None:
    if "recipe" in report:
        case = NativeCase.from_recipe(
            VideoRecipe.model_validate(report["recipe"]), report["resolution"]
        )
    else:
        case = CASES[report["case"]]

    def progress(message: str, fraction: float | None = None) -> None:
        report["stage"] = message
        report["stage_progress"] = fraction
        checkpoint()

    def stage(message: str, fraction: float | None) -> None:
        progress(f"第 {len(report['results'])}/{runs} 轮 · {message}", fraction)

    with native_session(binary, models, case, report, progress, check_idle) as engine:
        for idx in range(runs):
            check_idle()
            sample = report["inputs"][idx]
            row: dict[str, Any] = {"round": idx + 1, **sample}
            report["results"].append(row)
            filename = f"{idx + 1:02d}-output." + ("png" if engine.frames == 1 else "mp4")
            temp = models.parent / filename
            metrics, media = engine.generate(sample["prompt"], sample["seed"], temp, stage)
            data = temp.read_bytes()
            (folder / filename).write_bytes(data)
            temp.unlink()
            row.update(
                output=filename,
                status="completed",
                sha256=hashlib.sha256(data).hexdigest(),
                metrics=metrics,
                media=media,
            )
            stage(f"已校验 · {metrics['elapsed_s']}s", None)
            print(f"推理 {metrics['elapsed_s']} 秒 · 阶段 {metrics['stage_wall_s']}", flush=True)
    report["passed"] = True
