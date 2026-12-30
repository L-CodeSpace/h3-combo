from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

from h3_combo.catalog import FEATURES, FeatureId
from h3_combo.config import AppSettings

logger = logging.getLogger(__name__)

BUNDLED_SKILLS_DIR = Path(__file__).resolve().parent / "skills"

# 纯 Tela 下 H3-Video (pi-H3 1.5 / AnyFlow 2.0)、H3-Image 与 Ideogram 4.6 均为免 CFG 蒸馏推理
DISTILLED_NO_NEGATIVE_FEATURES: frozenset[FeatureId] = frozenset(
    {
        FeatureId.VIDEO_TELA,
        FeatureId.IMAGE_T2I,
        FeatureId.IMAGE_IDEOGRAM,
    }
)


@dataclass(frozen=True, slots=True)
class PromptSceneContext:
    """单次提示词润色请求携带的实时工作台场景与参数上下文。"""

    mode: str
    feature_id: FeatureId | None = None
    width: int | None = None
    height: int | None = None
    duration_sec: int | None = None
    generate_audio: bool | None = None
    ref_image_count: int = 0
    existing_negative_prompt: str = ""
    visual_labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResolvedSkillBundle:
    """按当前场景动态装配完成的 Skill 系统提示词与用户上下文块。"""

    scene_id: str
    scene_label: str
    skill_names: tuple[str, ...]
    supports_negative_prompt: bool
    system_prompt: str
    user_context_block: str


def _format_aspect_ratio(width: int | None, height: int | None) -> str | None:
    if not width or not height or width <= 0 or height <= 0:
        return None
    g = math.gcd(width, height)
    rw, rh = width // g, height // g
    ratio_f = width / height
    if rw > 32 or rh > 32:
        return f"{width}x{height} (~{ratio_f:.2f}:1)"
    return f"{width}x{height} ({rw}:{rh})"


class PromptSkillRegistry:
    """模块化 Tela Prompt Skill 路由器（覆盖 MiniMax-H3 视频/图像 + Ideogram 4.6 dev）。"""

    def __init__(self, settings: AppSettings) -> None:
        self._bundled_dir = BUNDLED_SKILLS_DIR
        self._override_dir = settings.prompt_skills_dir or (settings.cache_dir / "prompt_skills")

    @property
    def override_dir(self) -> Path:
        return self._override_dir

    def _read_skill_text(self, skill_name: str) -> tuple[str, bool]:
        filename = f"{skill_name}.md"
        override_path = self._override_dir / filename
        if override_path.is_file():
            try:
                content = override_path.read_text(encoding="utf-8").strip()
                if content:
                    return content, True
            except OSError as exc:
                logger.warning("读取外部自定义 Skill %s 失败，回退内置版本：%s", override_path, exc)

        bundled_path = self._bundled_dir / filename
        if bundled_path.is_file():
            return bundled_path.read_text(encoding="utf-8").strip(), False
        return "", False

    def _read_custom_global(self) -> str:
        custom_path = self._override_dir / "custom_global.md"
        if not custom_path.is_file():
            return ""
        try:
            return custom_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.warning("读取外部全局附加 Skill %s 失败：%s", custom_path, exc)
            return ""

    def resolve(
        self,
        ctx: PromptSceneContext,
        *,
        follow_input_language: bool = False,
        requested_language: str = "auto",
    ) -> ResolvedSkillBundle:
        scene_id, scene_label, skill_keys, submode_hint = self._route_scene(ctx)
        supports_neg = self._supports_negative_prompt(ctx)

        loaded_sections: list[str] = []
        loaded_names: list[str] = []
        for key in skill_keys:
            text, is_override = self._read_skill_text(key)
            if text:
                loaded_sections.append(text)
                loaded_names.append(f"{key}*" if is_override else key)

        custom_global = self._read_custom_global()
        if custom_global:
            loaded_sections.append(f"## Custom Workspace Rules\n{custom_global}")
            loaded_names.append("custom_global")

        lang_directive = self._build_language_directive(
            scene_id=scene_id,
            follow_input_language=follow_input_language,
            requested_language=requested_language,
        )
        neg_directive = (
            '- `negative_prompt` MUST be `""` (empty string) because Tela runs distilled '
            "few-step inference at CFG=1.0 without negative prompts."
        )
        vision_directive = (
            "## Multimodal Visual Grounding\n"
            "You are provided with compressed reference image(s) in the user message, each "
            "preceded by its slot tag. Ground identities, clothing, poses, spatial layout, "
            "lighting, colors, and visible text directly in what you observe."
            if ctx.visual_labels
            else ""
        )

        system_parts = [
            (
                "You are an expert prompt engineer for H3-Combo Studio (Tela native engine: "
                "MiniMax-H3 pi-H3 1.5 Video, MiniMax-H3-Image, and Ideogram 4.6 dev). "
                "Transform the user's brief idea into a single, production-ready prompt in ONE "
                "pass by strictly following the active skill specification below."
            ),
            *loaded_sections,
            f"## Target Sub-Mode Execution Hint\n{submode_hint}",
            f"## Output Language Policy\n{lang_directive}",
            vision_directive,
            (
                "## Strict Single-Shot JSON Output Contract\n"
                "Return ONLY one valid JSON object with no Markdown code fences, no preamble, "
                "and no trailing explanation:\n"
                '{"prompt": "<final prompt text>", "negative_prompt": ""}\n'
                "- `prompt` must contain ONLY the final ready-to-render prompt following the "
                "exact structure of the active skill (never include meta-commentary or "
                "'Aspect ratio:' footers).\n"
                f"{neg_directive}"
            ),
        ]
        system_prompt = "\n\n".join(part for part in system_parts if part.strip())
        user_context_block = self._build_user_context_block(ctx, scene_id=scene_id)

        return ResolvedSkillBundle(
            scene_id=scene_id,
            scene_label=scene_label,
            skill_names=tuple(loaded_names),
            supports_negative_prompt=supports_neg,
            system_prompt=system_prompt,
            user_context_block=user_context_block,
        )

    def _supports_negative_prompt(self, ctx: PromptSceneContext) -> bool:
        if ctx.feature_id is not None:
            return ctx.feature_id not in DISTILLED_NO_NEGATIVE_FEATURES
        return False

    def _route_scene(self, ctx: PromptSceneContext) -> tuple[str, str, tuple[str, ...], str]:
        fid = ctx.feature_id
        dur_str = f"{ctx.duration_sec:.2f}" if ctx.duration_sec else "5.00"
        dur_short = f"{ctx.duration_sec}s" if ctx.duration_sec else "5s"
        audio_tag = "无声" if ctx.generate_audio is False else "含立体声"

        # 1. Ideogram 4.6 dev (文生图 / 多图参考编辑)
        if fid == FeatureId.IMAGE_IDEOGRAM or ctx.mode == "image_edit":
            if ctx.ref_image_count > 0:
                return (
                    "ideogram_edit",
                    f"Ideogram 4.6 修图 · {ctx.ref_image_count}张参考图",
                    ("ideogram_46",),
                    (
                        "Active sub-mode: **Ideogram 4.6 dev Multi-Reference Edit** "
                        f"({ctx.ref_image_count} reference image(s)). Describe clearly what to "
                        "preserve from the reference image(s) and what to change; quote any "
                        "requested typography verbatim."
                    ),
                )
            ratio = _format_aspect_ratio(ctx.width, ctx.height)
            suffix = f" · {ratio}" if ratio else ""
            return (
                "ideogram_t2i",
                f"Ideogram 4.6 生图{suffix}",
                ("ideogram_46",),
                (
                    "Active sub-mode: **Ideogram 4.6 dev Text-to-Image & Typography**. "
                    "Write natural descriptive prose with crisp layout, lighting, and exact "
                    'quoted text ("...") if typography is requested.'
                ),
            )

        # 2. MiniMax-H3-Image 文生图
        if fid == FeatureId.IMAGE_T2I or ctx.mode == "image_t2i":
            ratio = _format_aspect_ratio(ctx.width, ctx.height)
            suffix = f" · {ratio}" if ratio else ""
            return (
                "image_t2i",
                f"H3-Image 文生图{suffix}",
                ("image_t2i",),
                (
                    "Active sub-mode: **MiniMax-H3-Image Text-to-Image**. Open with deliverable "
                    "and layout before style, describe concrete visible light/materials, quote "
                    "exact desired text, or state 'The image contains no text, letters, or "
                    "numbers.' if no lettering was requested."
                ),
            )

        # 3. MiniMax-H3 Ref2VA / 首尾帧图生视频
        if ctx.mode == "video_edit" or ctx.ref_image_count > 0:
            return (
                "video_ref2va",
                f"Tela Ref2VA / 图生参考 · {dur_short} · {audio_tag}",
                ("video_base", "video_ref2va"),
                (
                    f"Active sub-mode: **Ref2VA / Image-Video Reference** over `{dur_str}s` "
                    "for MiniMax-H3. Reference uploaded images as `<Picture 1..N>` and videos "
                    "as `<Video 1..K>` (or describe continuation from opening/closing frames "
                    "in FL2VA mode). Start directly with `integrated_multimodal_description:`."
                ),
            )

        # 4. MiniMax-H3 Tela 文生视频（pi-H3 1.5 / AnyFlow 2.0）
        return (
            "video_t2va",
            f"Tela π-H3 1.5 视频 · {dur_short} · {audio_tag}",
            ("video_base",),
            (
                f"Active sub-mode: **T2VA (Text-to-Video-Audio)** over `{dur_str}s` for "
                "MiniMax-H3 (pi-H3 1.5 / AnyFlow 2.0). Start directly with "
                "`integrated_multimodal_description: [Shot 1] ...`, followed by blank lines "
                "and `overall_soundscape:` and `non_diegetic_music:`."
            ),
        )

    def _build_language_directive(
        self,
        *,
        scene_id: str,
        follow_input_language: bool,
        requested_language: str,
    ) -> str:
        if requested_language == "en":
            return (
                "Write the entire prompt in natural, vivid English; preserve any explicit "
                "quoted dialogue or visible scene text verbatim in its original language."
            )
        if follow_input_language or requested_language == "zh":
            if scene_id.startswith("ideogram"):
                return (
                    "Follow the user's input language for descriptive prose while keeping any "
                    'quoted typography strings ("...") exact in their original language.'
                )
            return (
                "Follow the user's input language for descriptive prose (if the user wrote "
                "Chinese, write the narrative description in natural, cinematic Chinese). "
                "HOWEVER, keep all required MiniMax structural field names "
                "(`integrated_multimodal_description:`, `overall_soundscape:`, "
                "`non_diegetic_music:`), shot/time tags (`[Shot 1]`, `At 00:xx.000`), and "
                "dialogue tags (`<d>[Chinese] ...</d>`) intact."
            )
        return (
            "Write structural headers, camera motions, and visual/audio descriptions in natural, "
            "vivid English to match model training distributions. Preserve all quoted dialogue "
            "and visible on-screen/in-image text verbatim in their original language."
        )

    def _build_user_context_block(self, ctx: PromptSceneContext, *, scene_id: str) -> str:
        lines: list[str] = ["[Runtime Generation Context]"]
        if ctx.feature_id is not None and ctx.feature_id in FEATURES:
            spec = FEATURES[ctx.feature_id]
            lines.append(f"- Target Model: {ctx.feature_id.value} — {spec.display_name}")
        lines.append(f"- Active Scene: {scene_id}")

        ratio = _format_aspect_ratio(ctx.width, ctx.height)
        if ratio:
            lines.append(f"- Output Canvas: {ratio}")
        if ctx.duration_sec is not None:
            lines.append(f"- Video Duration: {ctx.duration_sec}.00 seconds")
        if ctx.generate_audio is not None:
            audio_state = (
                "ENABLED" if ctx.generate_audio else "DISABLED (set soundscape & music to N/A)"
            )
            lines.append(f"- Native Stereo Audio Generation: {audio_state}")
        if ctx.ref_image_count > 0:
            lines.append(f"- Uploaded Reference Images: {ctx.ref_image_count}")
        if ctx.visual_labels:
            lines.append(f"- Attached Visual Previews: {', '.join(ctx.visual_labels)}")
        return "\n".join(lines)
