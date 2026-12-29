from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from h3_combo.server.schemas import LoraPresetInfo

logger = logging.getLogger(__name__)

BUILTIN_LORA_PRESETS: tuple[LoraPresetInfo, ...] = (
    LoraPresetInfo(
        id="h3-turbo-4step",
        name="Turbo 4 步极速加速",
        category="turbo",
        repo_or_path="lightx2v/Minimax-h3-Turbo",
        weight_name="minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors",
        default_scale=1.0,
        description="LightX2V 官方 4 步蒸馏加速插件，配合 20B/33B FL2VA 大幅提速。",
        modality="video",
    ),
    LoraPresetInfo(
        id="h3-turbo-8step",
        name="Turbo 8 步均衡加速",
        category="turbo",
        repo_or_path="lightx2v/Minimax-h3-Turbo",
        weight_name="minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors",
        default_scale=1.0,
        description="8 步均衡加速插件，在提速的同时保留更细腻的动态与光影层次。",
        modality="video",
    ),
    LoraPresetInfo(
        id="h3-cam-orbit",
        name="360° 环绕运镜",
        category="camera",
        repo_or_path="pablodawson/MiniMax-H3-360-Orbit-LoRA",
        weight_name="minimax_h3_flf2v_lora_v1.safetensors",
        default_scale=0.85,
        description="围绕人物或产品流畅 360° 环绕旋转，增强空间立体感。",
        modality="video",
    ),
    LoraPresetInfo(
        id="h3-realism-people",
        name="写实人像电影质感",
        category="style",
        repo_or_path="fal/MiniMax-H3-Realism-People-LoRA",
        weight_name="h3-realism-people-t2v-i2v-r2v.safetensors",
        default_scale=0.75,
        description="增强自然肤质纹理、柔和电影打光与人物真实神态，适配文生/图生/多参考。",
        modality="video",
    ),
    LoraPresetInfo(
        id="h3-video-char-swap",
        name="Ref2VA 视频换角增强",
        category="style",
        repo_or_path="akatz-ai/MiniMax-H3-Character-Swap-LoRA",
        weight_name="h3_character_swap_v1.5.safetensors",
        default_scale=0.9,
        description="强化 Ref2VA 视频主体替换时的人脸身份一致性与动作贴合度。",
        modality="video",
    ),
    LoraPresetInfo(
        id="h3-image-char-swap",
        name="H3-Image 角色换人增强",
        category="style",
        repo_or_path="akatz-ai/MiniMax-H3-Image-Character-Swap-LoRA",
        weight_name="h3_image_character_swap_v1.safetensors",
        default_scale=0.9,
        description="专用于 H3-Image 多图修图的人物身份迁移与服饰自然融合。",
        modality="image",
    ),
)


TURBO_STEPS = {
    (item.repo_or_path, item.weight_name): int(item.id.split("-")[-1].removesuffix("step"))
    for item in BUILTIN_LORA_PRESETS
    if item.category == "turbo"
}
TURBO_STEPS[
    (
        "Comfy-Org/MiniMax-H3",
        "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    )
] = 8


def _infer_local_lora_modality(path: Path) -> Literal["video", "image", "both"]:
    lower = path.as_posix().lower()
    if any(tok in lower for tok in ("image", "qwen", "flux", "img")):
        return "image"
    if any(tok in lower for tok in ("video", "fl2v", "ref2v", "i2v", "t2v", "camera", "orbit")):
        return "video"
    return "both"


def discover_lora_presets(lora_dir: Path | None) -> list[LoraPresetInfo]:
    """合并内置精选 LoRA 与 `H3_LORA_DIR` 本地目录自动扫描到的 .safetensors 插件。"""
    results: list[LoraPresetInfo] = list(BUILTIN_LORA_PRESETS)
    if lora_dir is None or not lora_dir.is_dir():
        return results

    try:
        candidates = sorted(
            p for p in lora_dir.rglob("*.safetensors") if p.is_file() and p.stat().st_size > 0
        )
    except OSError as exc:
        logger.warning("扫描本地 LoRA 目录 %s 失败：%s", lora_dir, exc)
        return results

    for idx, file_path in enumerate(candidates[:64], start=1):
        rel = file_path.relative_to(lora_dir)
        modality = _infer_local_lora_modality(rel)
        size_mb = file_path.stat().st_size / (1024 * 1024)
        results.append(
            LoraPresetInfo(
                id=f"local-lora-{idx}-{file_path.stem[:32]}",
                name=f"本地 · {file_path.stem}",
                category="style",
                repo_or_path=str(file_path.resolve()),
                weight_name=file_path.name,
                default_scale=0.8,
                description=f"自动扫描自本地目录（{rel.as_posix()} · {size_mb:.1f} MB）",
                modality=modality,
            )
        )
    return results
