"""零 PyTorch 原生 Tela 独立图/视频超分服务（SeedVR2 3B/7B INT8 ×2 & RelayVSR ×2/×4）。"""

from __future__ import annotations

import importlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from h3_combo import tela_assets as assets
from h3_combo.pipelines.media_io import mux_video_and_audio_mp4

logger = logging.getLogger(__name__)

UpscaleEngineId = Literal["seedvr2_3b", "seedvr2_7b", "relayvsr_x2", "relayvsr_x4"]
UpscaleColorFix = Literal["lab", "wavelet", "adain", "off"]

_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".webm", ".mkv"})
_UPSCALE_SUFFIXES = (
    "_seedvr2_7b_2x",
    "_seedvr2_2x",
    "_relayvsr_4x",
    "_relayvsr_2x",
)


@dataclass(frozen=True)
class UpscaleEngineSpec:
    """单个原生 Tela 超分引擎的 CLI 规格、权重清单与显存预算。"""

    engine_id: UpscaleEngineId
    label: str
    cli_spec: str
    scale: int
    weights: tuple[tuple[str, assets.Weight], ...]
    supports_color_fix: bool
    vram_budget: str
    min_free_vram_gb: float
    suffix: str


UPSCALE_SPECS: dict[UpscaleEngineId, UpscaleEngineSpec] = {
    "seedvr2_3b": UpscaleEngineSpec(
        engine_id="seedvr2_3b",
        label="SeedVR2 3B INT8 ×2",
        cli_spec="seedvr2",
        scale=2,
        weights=(
            ("diffusion_models", assets.SEEDVR2_3B),
            ("vae", assets.SEEDVR2_VAE),
        ),
        supports_color_fix=True,
        vram_budget="14gb",
        min_free_vram_gb=8.0,
        suffix="_seedvr2_2x",
    ),
    "seedvr2_7b": UpscaleEngineSpec(
        engine_id="seedvr2_7b",
        label="SeedVR2 7B Sharp INT8 ×2",
        cli_spec="seedvr2-7b",
        scale=2,
        weights=(
            ("diffusion_models", assets.SEEDVR2_7B),
            ("vae", assets.SEEDVR2_VAE),
        ),
        supports_color_fix=True,
        vram_budget="16gb",
        min_free_vram_gb=12.0,
        suffix="_seedvr2_7b_2x",
    ),
    "relayvsr_x2": UpscaleEngineSpec(
        engine_id="relayvsr_x2",
        label="RelayVSR ×2 极速",
        cli_spec="relayvsr",
        scale=2,
        weights=(
            ("diffusion_models", assets.RELAY_DIT),
            ("vae", assets.RELAY_VAE),
        ),
        supports_color_fix=False,
        vram_budget="12gb",
        min_free_vram_gb=6.0,
        suffix="_relayvsr_2x",
    ),
    "relayvsr_x4": UpscaleEngineSpec(
        engine_id="relayvsr_x4",
        label="RelayVSR ×4 极致放大",
        cli_spec="relayvsr-x4",
        scale=4,
        weights=(
            ("diffusion_models", assets.RELAY_X4_DIT),
            ("vae", assets.RELAY_X4_VAE),
        ),
        supports_color_fix=False,
        vram_budget="14gb",
        min_free_vram_gb=8.0,
        suffix="_relayvsr_4x",
    ),
}


@dataclass(frozen=True)
class UpscaleResult:
    """独立超分输出产物与实测指标。"""

    output_path: Path
    engine: UpscaleEngineId
    scale: int
    width: int
    height: int
    elapsed_s: float
    provider: str
    media_type: Literal["image", "video"]


def resolve_upscale_paths(
    src_path: Path,
    engine: UpscaleEngineId,
) -> tuple[Path, Path]:
    """解析超分输入与输出路径：自动回溯原始未超分产物，防止对已放大文件二次套娃超分 OOM。"""
    spec = UPSCALE_SPECS[engine]
    base_stem = src_path.stem
    for suffix in _UPSCALE_SUFFIXES:
        if base_stem.endswith(suffix):
            base_stem = base_stem[: -len(suffix)] or "output"
            break

    input_path = src_path
    if base_stem != src_path.stem:
        ext_candidates = (
            (src_path.suffix, ".mp4")
            if src_path.suffix.lower() in _VIDEO_EXTENSIONS
            else (src_path.suffix, ".png", ".jpg", ".jpeg", ".webp")
        )
        for ext in ext_candidates:
            candidate = src_path.parent / f"{base_stem}{ext}"
            if candidate.is_file():
                input_path = candidate
                break

    out_ext = ".mp4" if input_path.suffix.lower() in _VIDEO_EXTENSIONS else ".png"
    out_path = src_path.parent / f"{base_stem}{spec.suffix}{out_ext}"
    return input_path, out_path


def _probe_media_dimensions(path: Path, *, is_video: bool) -> tuple[int, int]:
    if not is_video:
        with Image.open(path) as img:
            return img.size
    try:
        av_mod = importlib.import_module("av")
    except ModuleNotFoundError:
        return 0, 0
    with av_mod.open(str(path)) as container:
        if container.streams.video:
            stream = container.streams.video[0]
            return int(stream.codec_context.width or 0), int(stream.codec_context.height or 0)
    return 0, 0


def _run_mock_upscale(
    src_path: Path,
    out_path: Path,
    *,
    spec: UpscaleEngineSpec,
    is_video: bool,
) -> tuple[int, int]:
    if not is_video:
        with Image.open(src_path) as img:
            w, h = img.size
            target_w = min(4096, max(16, w * spec.scale))
            target_h = min(4096, max(16, h * spec.scale))
            resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            resized.save(out_path, format="PNG")
            return target_w, target_h

    try:
        av_mod = importlib.import_module("av")
    except ModuleNotFoundError:
        shutil.copy2(src_path, out_path)
        return min(1920, 256 * spec.scale), min(1920, 256 * spec.scale)

    frames: list[Image.Image] = []
    target_w = 0
    target_h = 0
    fps = 24
    try:
        with av_mod.open(str(src_path)) as container:
            if container.streams.video:
                v_stream = container.streams.video[0]
                if v_stream.average_rate:
                    fps = max(1, round(float(v_stream.average_rate)))
                for frame in container.decode(video=0):
                    pil = frame.to_image().convert("RGB")
                    if target_w == 0 or target_h == 0:
                        w, h = pil.size
                        factor = min(float(spec.scale), 1920.0 / float(max(w, h, 1)))
                        target_w = max(32, (round(w * factor) // 2) * 2)
                        target_h = max(32, (round(h * factor) // 2) * 2)
                    frames.append(pil.resize((target_w, target_h), Image.Resampling.LANCZOS))
    except Exception:
        shutil.copy2(src_path, out_path)
        return min(1920, 256 * spec.scale), min(1920, 256 * spec.scale)
    if not frames:
        shutil.copy2(src_path, out_path)
        return min(1920, 256 * spec.scale), min(1920, 256 * spec.scale)
    mux_video_and_audio_mp4(frames, None, 32000, out_path, fps=fps)
    return target_w, target_h


class TelaUpscalerService:
    """复用 Tela v0.6.4 原生 `tela render --upscaler` 实现零 PyTorch 2D/3D 独立超分。"""

    def __init__(
        self,
        *,
        mock: bool = False,
        hf_token: str | None = None,
        cache_root: Path | None = None,
    ) -> None:
        self._mock = bool(mock)
        self._hf_token = hf_token
        self._cache_root = cache_root or (Path.home() / ".cache/h3-combo/tela")

    @staticmethod
    def min_free_vram_gb(engine: UpscaleEngineId) -> float:
        return UPSCALE_SPECS[engine].min_free_vram_gb

    def upscale_artifact(
        self,
        src_path: Path,
        out_path: Path,
        *,
        engine: UpscaleEngineId = "seedvr2_3b",
        color_fix: UpscaleColorFix = "lab",
        seed: int = 42,
    ) -> UpscaleResult:
        spec = UPSCALE_SPECS[engine]
        is_video = src_path.suffix.lower() in _VIDEO_EXTENSIONS
        media_type: Literal["image", "video"] = "video" if is_video else "image"
        t0 = time.monotonic()

        if self._mock:
            out_w, out_h = _run_mock_upscale(src_path, out_path, spec=spec, is_video=is_video)
            return UpscaleResult(
                output_path=out_path,
                engine=engine,
                scale=spec.scale,
                width=out_w,
                height=out_h,
                elapsed_s=round(time.monotonic() - t0, 3),
                provider="mock",
                media_type=media_type,
            )

        self._cache_root.mkdir(parents=True, exist_ok=True)
        report: dict[str, Any] = {}
        binary = assets.prepare_runtime(self._cache_root, report, creation=True, need_slerp=False)

        with tempfile.TemporaryDirectory(prefix="h3-upscale-") as tmp_dir:
            models_dir = Path(tmp_dir) / "models"
            models_dir.mkdir(parents=True, exist_ok=True)

            def _noop_progress(msg: str, _frac: float | None = None) -> None:
                logger.info("Tela Upscaler [%s] %s", engine, msg)

            assets.prepare_weights(
                models_dir,
                list(spec.weights),
                [],
                _noop_progress,
                hf_token=self._hf_token,
            )

            upscaler_arg = spec.cli_spec
            if spec.supports_color_fix and color_fix != "lab":
                upscaler_arg = f"{spec.cli_spec}:color-fix={color_fix}"

            tmp_out = Path(tmp_dir) / out_path.name
            cmd = [
                str(binary),
                "render",
                "--models",
                str(models_dir),
                "-i",
                str(src_path),
                "--upscaler",
                upscaler_arg,
                "--vram-budget",
                spec.vram_budget,
                "--seed",
                str(seed),
                "-o",
                str(tmp_out),
            ]
            env = {**os.environ, "TELA_OFFLINE": "1"}
            logger.info(
                "启动 Tela 原生超分：%s (%s -> %s)", upscaler_arg, src_path.name, out_path.name
            )
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
            if proc.returncode != 0 or not tmp_out.is_file():
                raw_err = (proc.stderr or proc.stdout or "").strip()
                sanitized = re.sub(r"https?://\S+|hf_[a-zA-Z0-9]{20,}", "[已隐藏]", raw_err)
                tail = sanitized[-800:] if sanitized else f"退出码 {proc.returncode}"
                raise RuntimeError(f"Tela 原生超分（{spec.label}）失败：{tail}")
            tmp_out.replace(out_path)

        out_w, out_h = _probe_media_dimensions(out_path, is_video=is_video)
        elapsed_s = round(time.monotonic() - t0, 3)
        logger.info(
            "Tela 原生超分完成：%s -> %s (%dx%d, %.2fs)",
            spec.label,
            out_path.name,
            out_w,
            out_h,
            elapsed_s,
        )
        return UpscaleResult(
            output_path=out_path,
            engine=engine,
            scale=spec.scale,
            width=out_w,
            height=out_h,
            elapsed_s=elapsed_s,
            provider="tela-cuda",
            media_type=media_type,
        )
