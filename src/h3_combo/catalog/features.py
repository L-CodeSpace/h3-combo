from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class FeatureId(StrEnum):
    """纯 Tela 引擎支持的生成功能标识。"""

    VIDEO_TELA = "video_tela"
    IMAGE_T2I = "image_t2i"
    IMAGE_IDEOGRAM = "image_ideogram"
    IMAGE_DIFFUSERS = "image_diffusers"


class FeatureModality(StrEnum):
    """生成模态类型。"""

    IMAGE = "image"
    VIDEO = "video"


class QualityPreset(StrEnum):
    """任务分辨率 / 画幅档位标签。"""

    P480 = "480p"
    P720 = "720p"
    P1080 = "1080p"
    IMG_1K = "1k"
    IMG_2K = "2k"
    IMG_4K = "4k"


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """功能静态元信息。"""

    id: FeatureId
    display_name: str
    modality: FeatureModality
    default_steps: int
    supports_audio: bool = False
    native_fps: int = 24


FEATURES: dict[FeatureId, FeatureSpec] = {
    FeatureId.VIDEO_TELA: FeatureSpec(
        id=FeatureId.VIDEO_TELA,
        display_name="MiniMax-H3 视频 (Tela · pi-H3 1.5 / AnyFlow 2.0)",
        modality=FeatureModality.VIDEO,
        default_steps=4,
        supports_audio=True,
        native_fps=24,
    ),
    FeatureId.IMAGE_T2I: FeatureSpec(
        id=FeatureId.IMAGE_T2I,
        display_name="MiniMax-H3-Image (Tela · 原生 16.82 MP)",
        modality=FeatureModality.IMAGE,
        default_steps=6,
    ),
    FeatureId.IMAGE_IDEOGRAM: FeatureSpec(
        id=FeatureId.IMAGE_IDEOGRAM,
        display_name="Ideogram 4.6 dev (Tela · 排版与多图参考编辑)",
        modality=FeatureModality.IMAGE,
        default_steps=12,
    ),
    FeatureId.IMAGE_DIFFUSERS: FeatureSpec(
        id=FeatureId.IMAGE_DIFFUSERS,
        display_name="Diffusers 扩展生图 (Z-Image Turbo / Krea-2 Turbo FP8)",
        modality=FeatureModality.IMAGE,
        default_steps=9,
    ),
}


def coerce_feature_id(raw: str | FeatureId) -> FeatureId:
    """兼容历史磁盘记录中的旧功能 ID，平滑映射到纯 Tela 功能。"""
    if isinstance(raw, FeatureId):
        return raw
    try:
        return FeatureId(raw)
    except ValueError:
        if raw.startswith("image_"):
            return FeatureId.IMAGE_T2I
        return FeatureId.VIDEO_TELA
