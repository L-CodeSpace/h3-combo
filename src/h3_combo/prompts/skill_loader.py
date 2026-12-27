from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

from h3_combo.catalog import FEATURES, FeatureId
from h3_combo.config import AppSettings

logger = logging.getLogger(__name__)

BUNDLED_SKILLS_DIR = Path(__file__).resolve().parent / "skills"

DISTILLED_NO_NEGATIVE_FEATURES: frozenset[FeatureId] = frozenset(
    {
        FeatureId.VIDEO_FLASH_FL2VA,
        FeatureId.VIDEO_FLASH_REF2VA,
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
    control_mode: str | None = None
    control_scale: float | None = None
    has_first_frame: bool = False
    has_last_frame: bool = False
    has_control_media: bool = False
    has_mask: bool = False
    ref_image_count: int = 0
    ref_video_count: int = 0
    ref_audio_count: int = 0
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
    """模块化 MiniMax H3 / H3-Image Prompt Skill 路由器（内置官方 Skill + 本地目录热覆盖）。"""

    def __init__(self, settings: AppSettings) -> None:
        self._bundled_dir = BUNDLED_SKILLS_DIR
        self._override_dir = settings.prompt_skills_dir or (settings.cache_dir / "prompt_skills")

    @property
    def override_dir(self) -> Path:
        return self._override_dir

    def _read_skill_text(self, skill_name: str) -> tuple[str, bool]:
        """读取指定名称的 Markdown Skill；若外部覆盖目录存在同名文件则优先热加载。"""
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

    def list_available_skills(self) -> list[dict[str, str]]:
        """列出当前所有内置及外部覆盖/自定义 Skill 清单（便于诊断与测试）。"""
        names: set[str] = set()
        if self._bundled_dir.is_dir():
            names.update(p.stem for p in self._bundled_dir.glob("*.md"))
        if self._override_dir.is_dir():
            names.update(p.stem for p in self._override_dir.glob("*.md"))

        items: list[dict[str, str]] = []
        for name in sorted(names):
            has_override = (self._override_dir / f"{name}.md").is_file()
            has_bundled = (self._bundled_dir / f"{name}.md").is_file()
            source = (
                "override"
                if (has_override and has_bundled)
                else "custom"
                if has_override
                else "bundled"
            )
            items.append({"name": name, "source": source})
        return items

    def resolve(
        self,
        ctx: PromptSceneContext,
        *,
        follow_input_language: bool = False,
        requested_language: str = "auto",
    ) -> ResolvedSkillBundle:
        """根据用户选择的模型、参数、能力与素材槽位，动态装配单次调用所需的全部 Skill 与上下文。"""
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
            follow_input_language=follow_input_language,
            requested_language=requested_language,
        )
        neg_directive = self._build_negative_prompt_directive(
            supports_neg=supports_neg,
            has_existing_neg=bool(ctx.existing_negative_prompt.strip()),
        )
        vision_directive = (
            "## Multimodal Visual Grounding\n"
            "You are provided with actual compressed reference image(s) / video keyframe(s) "
            "in the user message, each preceded by its exact slot tag (e.g. `[First Frame]`, "
            "`[<Picture 1>]`, `[<Video 1> Keyframe]`). Inspect every image carefully—ground "
            "identities, clothing, poses, spatial layout, lighting, colors, and visible text "
            "directly in what you observe rather than inventing contradicting details."
            if ctx.visual_labels
            else ""
        )

        system_parts = [
            (
                "You are an expert MiniMax-H3 & MiniMax-H3-Image prompt engineer inside "
                "H3-Combo Studio. Transform the user's brief idea into a single, production-ready "
                "MiniMax H3 prompt in ONE pass by strictly following the loaded official skill "
                "specifications and live runtime parameters below."
            ),
            *loaded_sections,
            f"## Target Sub-Mode Execution Hint\n{submode_hint}",
            f"## Output Language Policy\n{lang_directive}",
            vision_directive,
            (
                "## Strict Single-Shot JSON Output Contract\n"
                "Return ONLY one valid JSON object with no Markdown code fences, no preamble, "
                "and no trailing explanation:\n"
                '{"prompt": "<final H3 prompt text>", '
                '"negative_prompt": "<negative prompt or empty string>"}\n'
                "- `prompt` must contain ONLY the final ready-to-render prompt following the "
                "exact structure of the active skill (use `\\n` inside the JSON string for "
                "required blank lines between sections; never include meta-commentary or "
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
        return True

    def _route_scene(
        self, ctx: PromptSceneContext
    ) -> tuple[str, str, tuple[str, ...], str]:
        fid = ctx.feature_id
        dur_str = f"{ctx.duration_sec:.2f}" if ctx.duration_sec else "5.00"
        dur_short = f"{ctx.duration_sec}s" if ctx.duration_sec else "5s"
        audio_tag = "无声" if ctx.generate_audio is False else "含音效"

        # 1. Viggle 换角 / 全景重拍
        if fid == FeatureId.VIDEO_VIGGLE_ANIMATE:
            return (
                "video_viggle_animate",
                f"Viggle 换角 · {dur_short}",
                ("video_ref2va", "video_viggle"),
                (
                    f"Active sub-mode: **Viggle One-Click Character Swap** (`{dur_str}s`). "
                    "Use the 6-section Ref2VA format. Map `<Picture 1>` as `<Subject 1>` "
                    "(character identity/outfit) and `<Video 1>` as the motion/camera/scene source."
                ),
            )
        if fid == FeatureId.VIDEO_VIGGLE_REMAKE:
            return (
                "video_viggle_remake",
                f"Viggle 重拍 · {dur_short}",
                ("video_ref2va", "video_viggle"),
                (
                    f"Active sub-mode: **Viggle Full-Scene Remake** (`{dur_str}s`). "
                    "Use the 6-section Ref2VA format. Preserve choreography and pacing from "
                    "`<Video 1>` while transforming the world, style, or character as requested."
                ),
            )

        # 2. Video ControlNet-Union
        if fid in (FeatureId.VIDEO_CONTROLNET_PRUNED, FeatureId.VIDEO_CONTROLNET_PRO):
            cmode = ctx.control_mode or "canny"
            return (
                "video_controlnet",
                f"视频控镜 · {cmode} · {dur_short}",
                ("video_base", "video_controlnet"),
                (
                    f"Active sub-mode: **Video ControlNet-Union (`{cmode}`, "
                    f"scale={ctx.control_scale or 0.8:.2f})** over `{dur_str}s`. "
                    "Use the base 3-field H3 structure (`integrated_multimodal_description`, "
                    "`overall_soundscape`, `non_diegetic_music`) aligned with the control video."
                ),
            )

        # 3. Video Ref2VA 多参考编辑
        if (
            fid
            in (
                FeatureId.VIDEO_FLASH_REF2VA,
                FeatureId.VIDEO_PRUNED_REF2VA,
                FeatureId.VIDEO_PRO_REF2VA,
            )
            or ctx.mode == "video_edit"
        ):
            return (
                "video_ref2va",
                f"Ref2VA 多参考 · {dur_short} · {audio_tag}",
                ("video_ref2va",),
                (
                    f"Active sub-mode: **Ref2VA Full-Reference Video** (`{dur_str}s`). "
                    "Use the exact 6-section Ref2VA format (`subject_definitions`, `summary`, "
                    "`retention_analysis`, `detailed_description`, `overall_soundscape`, "
                    "`non_diegetic_music`) and keep every `<Picture N>`, `<Video N>`, `<Audio N>` "
                    "tag consistent."
                ),
            )

        # 4. Image ControlNet-Union
        if fid == FeatureId.IMAGE_CONTROLNET:
            cmode = ctx.control_mode or "canny"
            base_img_skill = "image_edit" if ctx.ref_image_count > 0 else "image_t2i"
            return (
                "image_controlnet",
                f"结构控图 · {cmode}",
                (base_img_skill, "image_controlnet"),
                (
                    f"Active sub-mode: **H3-Image ControlNet-Union (`{cmode}`, "
                    f"scale={ctx.control_scale or 0.8:.2f})**. "
                    + (
                        "A mask image is attached for local inpainting."
                        if ctx.has_mask
                        else "Respect the structural layout from the control image."
                    )
                ),
            )

        # 5. Image Multi-Reference Edit
        if fid == FeatureId.IMAGE_EDIT or ctx.mode == "image_edit" or (
            ctx.mode == "image_t2i" and ctx.ref_image_count > 0
        ):
            count_note = f"{ctx.ref_image_count}张参考图" if ctx.ref_image_count > 0 else "多图编辑"
            return (
                "image_edit",
                f"图像编辑 · {count_note}",
                ("image_edit",),
                (
                    "Active sub-mode: **H3-Image Multi-Reference Edit**. Write ONE continuous "
                    "plain-text paragraph (no headings) in the exact order: source definitions "
                    "(`<Picture N>` -> `<Subject N>`) -> `The target image ...` + independent "
                    "preservation/transfer relationships -> changed and new details."
                ),
            )

        # 6. Image Text-to-Image
        if fid == FeatureId.IMAGE_T2I or ctx.mode == "image_t2i":
            ratio = _format_aspect_ratio(ctx.width, ctx.height)
            suffix = f" · {ratio}" if ratio else ""
            return (
                "image_t2i",
                f"文生图{suffix}",
                ("image_t2i",),
                (
                    "Active sub-mode: **H3-Image Text-to-Image**. Open with deliverable/task "
                    "and layout before style, describe concrete visible light/materials, quote "
                    "exact desired text, or state 'The image contains no text, letters, or "
                    "numbers.' if no lettering was requested."
                ),
            )

        # 7. Video Base (FL2VA / I2VA / L2VA / T2VA)
        if ctx.has_first_frame and ctx.has_last_frame:
            return (
                "video_fl2va",
                f"FL2VA 首尾帧 · {dur_short} · {audio_tag}",
                ("video_base",),
                (
                    f"Active sub-mode: **FL2VA (First + Last Frame)** over `{dur_str}s`. "
                    "Start line 1 with the exact FL2VA alignment header referencing `Picture 1` "
                    f"at `0.00`-second mark and `Picture 2` at `{dur_str}`-second mark, followed "
                    "by a blank line and the 3 core fields. Prefer a single continuous shot "
                    "bridging the exact first frame to the exact last frame."
                ),
            )
        if ctx.has_first_frame:
            return (
                "video_i2va",
                f"I2VA 图生视频 · {dur_short} · {audio_tag}",
                ("video_base",),
                (
                    f"Active sub-mode: **I2VA (First Frame)** over `{dur_str}s`. "
                    "Start line 1 with the exact I2VA alignment header referencing `<Picture 1>` "
                    "at `0.00` seconds, followed by a blank line and the 3 core fields. Anchor "
                    "`[Shot 1]` to the attached first frame and develop forward."
                ),
            )
        if ctx.has_last_frame:
            return (
                "video_l2va",
                f"L2VA 尾帧收敛 · {dur_short} · {audio_tag}",
                ("video_base",),
                (
                    f"Active sub-mode: **L2VA (Last Frame)** over `{dur_str}s`. "
                    "Start line 1 with the exact L2VA alignment header referencing `<Picture 1>` "
                    f"at `{dur_str}`-second mark, followed by a blank line and the 3 core fields. "
                    "Build a plausible opening and converge cleanly onto the attached last frame."
                ),
            )
        return (
            "video_t2va",
            f"T2VA 文生视频 · {dur_short} · {audio_tag}",
            ("video_base",),
            (
                f"Active sub-mode: **T2VA (Text-to-Video-Audio)** over `{dur_str}s`. "
                "No image-alignment header; start directly with "
                "`integrated_multimodal_description: [Shot 1] ...`, followed by blank lines "
                "and `overall_soundscape:` and `non_diegetic_music:`."
            ),
        )

    def _build_language_directive(
        self,
        *,
        follow_input_language: bool,
        requested_language: str,
    ) -> str:
        if requested_language == "en":
            return (
                "Write the entire prompt in natural, vivid English; preserve any explicit "
                "quoted dialogue or visible scene text verbatim in its original language."
            )
        if follow_input_language or requested_language == "zh":
            return (
                "Follow the user's input language for descriptive prose (if the user wrote "
                "Chinese, write the narrative description in natural, cinematic Chinese). "
                "HOWEVER, keep all required MiniMax structural field names "
                "(`integrated_multimodal_description:`, `overall_soundscape:`, "
                "`non_diegetic_music:`, `subject_definitions:`, `summary:`, "
                "`retention_analysis:`, `detailed_description:`), shot/time tags (`[Shot 1]`, "
                "`At 00:xx.000`), reference tokens (`<Picture N>`, `<Subject N>`, `<Video N>`, "
                "`<Audio N>`), relationship markers (`fully_preserved`, etc.), and dialogue "
                "tags (`<d>[Chinese] ...</d>`) intact."
            )
        return (
            "Follow MiniMax official best-practice language rules strictly: write structural "
            "headers, field names, camera motions, and visual/audio descriptions in natural, "
            "vivid English to match MiniMax H3's training distribution. Preserve all dialogue, "
            "lyrics inside `<d>...</d>`, and visible on-screen/in-image text verbatim in "
            "their original language (e.g., keep Chinese speech and Chinese signs in Chinese)."
        )

    def _build_negative_prompt_directive(
        self,
        *,
        supports_neg: bool,
        has_existing_neg: bool,
    ) -> str:
        if not supports_neg:
            return (
                "- `negative_prompt` MUST be `\"\"` (empty string) because the selected "
                "distilled Flash 14B model runs at CFG=1.0 and does not use negative prompts."
            )
        if has_existing_neg:
            return (
                "- The user already provided a custom negative prompt, so return "
                '`"negative_prompt": ""` unless there is a critical conflict.'
            )
        return (
            "- `negative_prompt` should be a concise comma-separated list (10–25 English words) "
            "of targeted visual/temporal/anatomical failure modes specific to this scene "
            "(e.g., unwanted text/watermarks, extra fingers, flickering, distorted motion, "
            "plastic skin); avoid bloated generic clichés."
        )

    def _build_user_context_block(self, ctx: PromptSceneContext, *, scene_id: str) -> str:
        lines: list[str] = ["[Runtime Generation Context]"]
        if ctx.feature_id is not None and ctx.feature_id in FEATURES:
            spec = FEATURES[ctx.feature_id]
            tier_hint = (
                "distilled 14B Flash (fast, CFG=1.0, no negative prompt)"
                if ctx.feature_id in DISTILLED_NO_NEGATIVE_FEATURES
                else f"{spec.display_name} (supports CFG negative prompt)"
            )
            lines.append(f"- Target Model: {ctx.feature_id.value} — {tier_hint}")
        lines.append(f"- Active Scene: {scene_id}")

        ratio = _format_aspect_ratio(ctx.width, ctx.height)
        if ratio:
            lines.append(f"- Output Canvas: {ratio}")
        if ctx.duration_sec is not None:
            lines.append(f"- Video Duration: {ctx.duration_sec}.00 seconds")
        if ctx.generate_audio is not None:
            audio_state = (
                "ENABLED"
                if ctx.generate_audio
                else "DISABLED (set soundscape & music to N/A)"
            )
            lines.append(f"- Native Stereo Audio Generation: {audio_state}")
        if ctx.control_mode:
            scale_txt = f" (scale={ctx.control_scale:.2f})" if ctx.control_scale else ""
            lines.append(f"- ControlNet Mode: {ctx.control_mode}{scale_txt}")

        slots: list[str] = []
        if ctx.has_first_frame:
            slots.append("first_frame")
        if ctx.has_last_frame:
            slots.append("last_frame")
        if ctx.has_control_media:
            slots.append("control_reference")
        if ctx.has_mask:
            slots.append("inpaint_mask")
        if ctx.ref_image_count > 0:
            slots.append(f"ref_images={ctx.ref_image_count} (<Picture 1..{ctx.ref_image_count}>)")
        if ctx.ref_video_count > 0:
            slots.append(f"ref_videos={ctx.ref_video_count} (<Video 1..{ctx.ref_video_count}>)")
        if ctx.ref_audio_count > 0:
            slots.append(f"ref_audios={ctx.ref_audio_count} (<Audio 1..{ctx.ref_audio_count}>)")
        if slots:
            lines.append(f"- Uploaded Media Slots: {', '.join(slots)}")
        if ctx.visual_labels:
            lines.append(f"- Attached Visual Previews: {', '.join(ctx.visual_labels)}")
        return "\n".join(lines)
