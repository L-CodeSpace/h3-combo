from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any


def build_rule_enhanced_prompt(prompt: str, mode: str, language: str = "auto") -> str:
    """在未配置外接润色模型时，按 H3 最佳实践生成结构化电影级扩写提示词。"""
    cleaned = prompt.strip()
    if not cleaned:
        return ""
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in cleaned)
    use_zh = language == "zh" or (language == "auto" and has_cjk)

    if mode == "image_edit":
        if use_zh:
            return (
                f"{cleaned}。保持原图主体身份、面部结构与关键构图一致，"
                "边缘融合自然无痕迹，全局光影与材质反射协调统一，超清细节。"
            )
        return (
            f"{cleaned}. Preserve subject identity, composition, and natural "
            "edge blending with consistent lighting, realistic textures, ultra-detailed."
        )
    if mode == "video_edit":
        if use_zh:
            return (
                f"{cleaned}。保持参考主体外观与动作连贯，电影级稳定运镜与自然景深过渡，"
                "同步匹配真实环境立体声与清晰声画对齐。"
            )
        return (
            f"{cleaned}. Maintain consistent subject identity and fluid motion, "
            "cinematic camera movement, natural depth of field, synchronized stereo ambience."
        )
    if mode == "video_gen":
        if use_zh:
            return (
                f"{cleaned}。电影级 24fps 实拍质感，缓慢平稳推进运镜，体积光与细腻皮肤/材质细节，"
                "自然物理动态，同步呈现层次丰富的 32kHz 立体声环境音效。"
            )
        return (
            f"{cleaned}. Cinematic 24fps film look, smooth camera tracking, "
            "volumetric lighting, realistic physics and micro-textures, "
            "rich synchronized 32kHz stereo ambient audio."
        )
    if use_zh:
        return (
            f"{cleaned}。电影级商业摄影质感，柔和主光与立体轮廓光，构图平衡，"
            "超高分辨率细腻材质纹理，自然景深与真实色彩层次。"
        )
    return (
        f"{cleaned}. Editorial photography, balanced composition, soft key light "
        "with subtle rim lighting, crisp micro-textures, natural depth of field, rich color."
    )


_PICTURE_TAG_RE = re.compile(r"<Picture\s+(\d+)>", re.IGNORECASE)


def _rewrite_picture_tags_for_flux3(text: str) -> str:
    """将统一工作台的 <Picture N>（1 起始）映射为 FLUX.3 的 <ref_image_{N-1}>（0 起始）。"""

    def _repl(match: re.Match[str]) -> str:
        idx = max(0, int(match.group(1)) - 1)
        return f"<ref_image_{idx}>"

    return _PICTURE_TAG_RE.sub(_repl, text)


def compile_qwen21_prompt(
    prompt: str,
    *,
    transparent_background: bool = False,
    qwen_layer_mode: str = "none",
    poster_text: str = "",
) -> str:
    """按 Qwen-Image 2.1 官方最佳实践拼接原生透明通道 RGBA 与精准文字海报提示词。"""
    parts: list[str] = []
    cleaned = prompt.strip()
    is_rgba = transparent_background or qwen_layer_mode in ("rgba_generate", "extract_subject")
    if is_rgba:
        parts.append("This is an RGBA image with transparency.")
    if qwen_layer_mode == "extract_subject":
        parts.append("Extract the main subject cleanly into an isolated transparent layer.")
    if cleaned:
        parts.append(cleaned)
    if poster_text.strip():
        parts.append(f'Render the exact crisp legible text "{poster_text.strip()}" clearly.')
    if is_rgba:
        parts.append("The image has alpha channel and the background is completely transparent.")
    return " ".join(parts).strip()


def compile_flux3_layout_prompt(
    prompt: str,
    bounding_boxes: Sequence[dict[str, Any]],
) -> str:
    """将 FLUX.3 0~1000 坐标框数组序列化为标准结构化布局与局部编辑指令。"""
    base_prompt = _rewrite_picture_tags_for_flux3(prompt.strip())
    if not bounding_boxes:
        return base_prompt

    blocks: list[dict[str, Any]] = []
    for idx, box in enumerate(bounding_boxes):
        action = str(box.get("action", "place"))
        region_id = str(box.get("id") or f"region_{idx + 1}")
        raw_bbox = [int(v) for v in box.get("bbox", (0, 0, 1000, 1000))]
        raw_src = box.get("source_bbox")
        desc = _rewrite_picture_tags_for_flux3(str(box.get("description", "")).strip())
        ref_idx = box.get("ref_image_index")
        if isinstance(ref_idx, int) and ref_idx >= 1:
            ref_token = f"<ref_image_{ref_idx - 1}>"
            if ref_token not in desc:
                desc = f"{ref_token} {desc}".strip()

        entry: dict[str, Any] = {"id": region_id}
        if action == "remove":
            entry["sourceBox"] = raw_bbox
            entry["targetBox"] = None
            entry["description"] = desc or "remove object cleanly and fill background naturally"
        elif action == "move":
            entry["sourceBox"] = [int(v) for v in raw_src] if raw_src else raw_bbox
            entry["targetBox"] = raw_bbox
            entry["description"] = desc or "move element to targetBox while keeping identity"
        elif action == "edit":
            entry["sourceBox"] = raw_bbox
            entry["targetBox"] = raw_bbox
            entry["description"] = desc or "edit region cleanly"
        else:
            entry["targetBox"] = raw_bbox
            entry["description"] = desc
        blocks.append(entry)

    layout_json = json.dumps(blocks, ensure_ascii=False)
    return f"{base_prompt} {layout_json}".strip()
