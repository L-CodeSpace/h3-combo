from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from h3_combo.config import AppSettings
from h3_combo.prompts import PromptSceneContext, PromptSkillRegistry

logger = logging.getLogger(__name__)


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def build_rule_enhanced_prompt(prompt: str, mode: str, language: str = "auto") -> str:
    """未配置外接大模型时的内置规则扩写器（适配 Tela H3 视频/图像与 Ideogram 4.6）。"""
    clean = prompt.strip()
    if not clean:
        return ""
    use_zh = (language == "zh") or (language == "auto" and _has_cjk(clean))
    if mode in ("video_gen", "video_edit"):
        if use_zh:
            return (
                f"integrated_multimodal_description: [Shot 1] {clean}。"
                "电影级稳定推镜，自然真实光影与丰富材质细节，动作流畅连贯。\n\n"
                "overall_soundscape: 贴合画面场景的自然立体声环境音，层次清晰。\n\n"
                "non_diegetic_music: 柔和克制的电影氛围配乐，与画面节奏自然融合。"
            )
        return (
            f"integrated_multimodal_description: [Shot 1] {clean}. "
            "Smooth cinematic camera movement, natural volumetric lighting, rich textures, "
            "physically coherent motion.\n\n"
            "overall_soundscape: Rich stereo ambient sound matching the visual environment.\n\n"
            "non_diegetic_music: Subtle atmospheric cinematic score matching the scene pacing."
        )
    if mode == "image_edit":
        if use_zh:
            return (
                f"{clean}。保持参考图主体身份、构图比例与未修改区域的自然光影和背景一致，"
                "边缘过渡细腻真实。"
            )
        return (
            f"{clean}. Preserve the untouched background, lighting, framing, and subject "
            "consistency from the reference image with seamless natural blending."
        )
    if use_zh:
        return f"{clean}，构图精致平衡，真实自然光影，细腻材质质感，高解析度清晰锐利，无多余水印。"
    return (
        f"{clean}, balanced composition, natural cinematic lighting, rich tactile materials, "
        "crisp high-resolution detail, clean framing without unwanted artifacts."
    )


class PromptLlmError(RuntimeError):
    """外接提示词润色模型调用或配置校验失败异常。"""

    def __init__(self, message: str, *, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class PromptLlmConfigRecord(BaseModel):
    """后端落盘保存的全局外接提示词润色模型配置（包含完整 API Key）。"""

    model_config = ConfigDict(extra="ignore")

    enabled: bool = Field(default=True, description="是否启用外接模型润色。")
    base_url: str = Field(default="", description="OpenAI 兼容接口 Base URL。")
    api_key: str = Field(default="", description="外接服务 API Key。")
    model: str = Field(default="", description="外接模型名称（可留空自动探测首个模型）。")
    follow_input_language: bool = Field(
        default=False,
        description=(
            "是否跟随用户输入语言输出描述正文；false 时遵循 MiniMax 官方规范"
            "（英文结构与描述，对白与画面文字保留原语言）。"
        ),
    )
    timeout_s: float = Field(default=30.0, ge=5.0, le=120.0, description="请求超时时间（秒）。")
    updated_at: datetime | None = Field(default=None, description="最近更新时间戳（UTC）。")


class PromptLlmConfigPublic(BaseModel):
    """对外展示的脱敏外接模型配置状态（绝不返回明文 API Key）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(description="是否启用外接润色模型。")
    configured: bool = Field(description="是否已配置可用 URL 且处于启用状态。")
    base_url: str = Field(description="当前配置的 API Base URL。")
    model: str = Field(description="当前配置的模型名称（留空表示自动探测）。")
    follow_input_language: bool = Field(description="是否跟随用户输入语言输出描述正文。")
    has_api_key: bool = Field(description="后端是否已保存 API Key。")
    api_key_masked: str = Field(description="脱敏后的 API Key 展示掩码。")
    timeout_s: float = Field(description="外接请求超时秒数。")
    skills_override_dir: str = Field(description="本地自定义 Prompt Skill 覆盖目录路径。")
    updated_at: datetime | None = Field(description="最近保存时间（UTC）。")


class PromptEnhanceResult(BaseModel):
    """单次提示词润色服务的完整返回结果。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enhanced_prompt: str
    negative_prompt: str = ""
    used_model: bool
    model_name: str | None = None
    scene_id: str = ""
    scene_label: str = ""
    skills_used: tuple[str, ...] = ()
    note: str = ""


def mask_api_key(api_key: str) -> str:
    """将 API Key 脱敏为前 3 后 4 位掩码，避免在接口与前端暴露明文密钥。"""
    cleaned = api_key.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:3]}****{cleaned[-4:]}"


def validate_base_url(raw_url: str) -> str:
    """校验并规范化外接模型 Base URL，仅允许 http/https 协议。"""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        msg = "API URL 格式无效，请填写以 http:// 或 https:// 开头的有效地址。"
        raise PromptLlmError(msg, status_code=422)
    return cleaned


def resolve_chat_completions_url(base_url: str) -> str:
    """将用户填写的 Base URL 智能推导为 OpenAI Chat Completions 完整地址。"""
    cleaned = validate_base_url(base_url)
    if not cleaned:
        msg = "尚未配置外接模型 API URL。"
        raise PromptLlmError(msg, status_code=422)
    if cleaned.endswith("/chat/completions"):
        return cleaned
    parsed = urlparse(cleaned)
    path = parsed.path.rstrip("/")
    if not path:
        return f"{cleaned}/v1/chat/completions"
    return f"{cleaned}/chat/completions"


def resolve_models_url(base_url: str) -> str:
    """将用户填写的 Base URL 智能推导为 OpenAI `/models` 模型列表地址。"""
    cleaned = validate_base_url(base_url)
    if not cleaned:
        msg = "尚未配置外接模型 API URL。"
        raise PromptLlmError(msg, status_code=422)
    if cleaned.endswith("/chat/completions"):
        prefix = cleaned[: -len("/chat/completions")].rstrip("/")
        return f"{prefix}/models"
    if cleaned.endswith("/models"):
        return cleaned
    parsed = urlparse(cleaned)
    path = parsed.path.rstrip("/")
    if not path:
        return f"{cleaned}/v1/models"
    return f"{cleaned}/models"


def _clean_llm_output(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"') or (cleaned[0] == "“" and cleaned[-1] == "”")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _parse_enhance_json_output(
    raw_text: str,
    *,
    supports_negative_prompt: bool,
) -> tuple[str, str]:
    """解析单次 LLM 调用返回的 JSON（含 prompt 与 negative_prompt），兼容代码块与纯文本回退。"""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except ValueError:
                parsed = None

    if isinstance(parsed, dict) and isinstance(parsed.get("prompt"), str):
        prompt_out = parsed["prompt"].strip()
        neg_raw = parsed.get("negative_prompt")
        neg_out = neg_raw.strip() if (supports_negative_prompt and isinstance(neg_raw, str)) else ""
        if prompt_out:
            return prompt_out, neg_out

    return _clean_llm_output(raw_text), ""


def _is_multimodal_rejection(status_code: int, raw_error_text: str) -> bool:
    """判断上游错误是否源于外接模型不支持多模态图像输入。"""
    if status_code not in (400, 404, 415, 422):
        return False
    lower = raw_error_text.lower()
    keywords = (
        "image_url",
        "image",
        "vision",
        "multimodal",
        "multi-modal",
        "unsupported content",
        "expected a string",
        "must be a string",
        "content type",
        "visual",
        "not support",
        "does not support",
    )
    return any(kw in lower for kw in keywords)


def _extract_http_error_message(resp: httpx.Response) -> str:
    detail = ""
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                detail = err["message"]
            elif isinstance(payload.get("message"), str):
                detail = payload["message"]
            elif isinstance(payload.get("detail"), str):
                detail = payload["detail"]
    except Exception:
        detail = resp.text[:240].strip()

    status = resp.status_code
    if status == 401:
        return f"外接模型认证失败（401）：请检查 API Key 是否正确。{detail}".strip()
    if status == 403:
        return f"外接模型拒绝访问（403）：请检查账号权限或区域限制。{detail}".strip()
    if status == 404:
        return f"外接接口或模型不存在（404）：请检查 Base URL 与模型名称。{detail}".strip()
    if status == 429:
        return f"外接模型触发限流或额度不足（429）：{detail}".strip()
    return f"外接模型返回 HTTP {status}：{detail or '请求失败'}".strip()


class PromptLlmService:
    """线程安全的全局外接提示词润色模型服务（所有用户共用，后端 JSON 持久化）。"""

    def __init__(
        self,
        settings: AppSettings,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._config_path = settings.prompt_llm_config_path or (
            settings.cache_dir / "prompt_llm_config.json"
        )
        self._skills = PromptSkillRegistry(settings)
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(follow_redirects=True)
        self._record = self._load_initial_config(settings)

    @property
    def skills(self) -> PromptSkillRegistry:
        return self._skills

    def close(self) -> None:
        """关闭内部复用的 httpx 连接池。"""
        if self._owns_client:
            self._client.close()

    def _load_initial_config(self, settings: AppSettings) -> PromptLlmConfigRecord:
        if self._config_path.is_file():
            try:
                raw = json.loads(self._config_path.read_text(encoding="utf-8"))
                return PromptLlmConfigRecord.model_validate(raw)
            except Exception as exc:
                logger.warning(
                    "读取外接润色配置 %s 失败，将回退默认配置：%s", self._config_path, exc
                )

        env_url = settings.prompt_llm_base_url.strip()
        env_key = settings.prompt_llm_api_key.strip()
        env_model = settings.prompt_llm_model.strip()
        if env_url:
            try:
                env_url = validate_base_url(env_url)
            except PromptLlmError:
                env_url = ""
        return PromptLlmConfigRecord(
            enabled=bool(env_url),
            base_url=env_url,
            api_key=env_key,
            model=env_model,
        )

    def _persist_locked(self) -> None:
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = self._record.model_dump_json(indent=2)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".prompt_llm_",
            suffix=".tmp",
            dir=str(self._config_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
            if os.name != "nt":
                os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, self._config_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _to_public(self, rec: PromptLlmConfigRecord) -> PromptLlmConfigPublic:
        has_key = bool(rec.api_key.strip())
        configured = bool(rec.enabled and rec.base_url.strip())
        return PromptLlmConfigPublic(
            enabled=rec.enabled,
            configured=configured,
            base_url=rec.base_url,
            model=rec.model,
            follow_input_language=rec.follow_input_language,
            has_api_key=has_key,
            api_key_masked=mask_api_key(rec.api_key),
            timeout_s=rec.timeout_s,
            skills_override_dir=str(self._skills.override_dir),
            updated_at=rec.updated_at,
        )

    def get_public_config(self) -> PromptLlmConfigPublic:
        """返回全局共享外接模型的脱敏配置状态。"""
        with self._lock:
            return self._to_public(self._record)

    def update_config(
        self,
        *,
        enabled: bool,
        base_url: str,
        model: str,
        api_key: str | None = None,
        clear_api_key: bool = False,
        follow_input_language: bool | None = None,
        timeout_s: float = 30.0,
    ) -> PromptLlmConfigPublic:
        """更新并原子持久化全局外接润色模型配置。"""
        normalized_url = validate_base_url(base_url)
        cleaned_model = model.strip()
        with self._lock:
            if clear_api_key:
                next_key = ""
            elif api_key is not None and api_key.strip() != "":
                next_key = api_key.strip()
            else:
                next_key = self._record.api_key

            next_follow_lang = (
                self._record.follow_input_language
                if follow_input_language is None
                else follow_input_language
            )

            self._record = PromptLlmConfigRecord(
                enabled=enabled,
                base_url=normalized_url,
                api_key=next_key,
                model=cleaned_model,
                follow_input_language=next_follow_lang,
                timeout_s=timeout_s,
                updated_at=datetime.now(UTC),
            )
            self._persist_locked()
            return self._to_public(self._record)

    def _resolve_credentials(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> tuple[str, str, str, float]:
        with self._lock:
            rec = self._record
        eff_url = (
            validate_base_url(base_url)
            if base_url is not None and base_url.strip()
            else rec.base_url
        )
        eff_key = api_key.strip() if api_key is not None and api_key.strip() else rec.api_key
        eff_model = model.strip() if model is not None and model.strip() else rec.model
        return eff_url, eff_key, eff_model, rec.timeout_s

    def _build_headers(self, api_key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def list_remote_models(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> list[str]:
        """向 OpenAI 兼容 `/models` 接口拉取可用模型 ID 列表。"""
        eff_url, eff_key, _, timeout_s = self._resolve_credentials(
            base_url=base_url,
            api_key=api_key,
        )
        models_url = resolve_models_url(eff_url)
        try:
            resp = self._client.get(
                models_url,
                headers=self._build_headers(eff_key),
                timeout=min(timeout_s, 20.0),
            )
        except httpx.TimeoutException as exc:
            raise PromptLlmError(f"拉取模型列表超时（{models_url}）。", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise PromptLlmError(f"无法连接外接模型服务：{exc}", status_code=502) from exc

        if resp.status_code >= 400:
            raise PromptLlmError(_extract_http_error_message(resp), status_code=502)

        try:
            data: Any = resp.json()
        except ValueError as exc:
            raise PromptLlmError("外接 `/models` 接口未返回合法 JSON。", status_code=502) from exc

        items = data.get("data") if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []

        ids: list[str] = []
        for entry in items:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                mid = entry["id"].strip()
                if mid:
                    ids.append(mid)
            elif isinstance(entry, str) and entry.strip():
                ids.append(entry.strip())
        return sorted(set(ids))

    def _call_chat_completion(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float,
        system_prompt: str,
        user_content: str | list[dict[str, Any]],
        has_visual_inputs: bool = False,
        max_tokens: int = 1600,
    ) -> tuple[str, str]:
        eff_model = model
        if not eff_model:
            remote_models = self.list_remote_models(base_url=base_url, api_key=api_key)
            if not remote_models:
                msg = "未填写模型名称，且无法从 /models 自动探测可用模型，请手动输入模型名称。"
                raise PromptLlmError(msg, status_code=422)
            eff_model = remote_models[0]

        endpoint = resolve_chat_completions_url(base_url)
        body: dict[str, Any] = {
            "model": eff_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.6,
            "max_tokens": max_tokens,
        }
        try:
            resp = self._client.post(
                endpoint,
                headers=self._build_headers(api_key),
                json=body,
                timeout=timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise PromptLlmError(
                f"外接模型响应超时（>{timeout_s:.0f}s）。", status_code=504
            ) from exc
        except httpx.HTTPError as exc:
            raise PromptLlmError(f"外接模型网络请求失败：{exc}", status_code=502) from exc

        if resp.status_code >= 400:
            err_msg = _extract_http_error_message(resp)
            if has_visual_inputs and _is_multimodal_rejection(resp.status_code, err_msg):
                raise PromptLlmError(
                    f"外接模型（{eff_model}）不支持多模态识图，无法读取上传的参考图/首尾帧，"
                    f"请更换支持视觉理解的多模态模型（如 Gemini 2.5 / GPT-4o）。{err_msg}",
                    status_code=502,
                )
            raise PromptLlmError(err_msg, status_code=502)

        try:
            payload: Any = resp.json()
        except ValueError as exc:
            raise PromptLlmError("外接模型返回非 JSON 响应。", status_code=502) from exc

        content = ""
        if isinstance(payload, dict):
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    msg_obj = first.get("message")
                    if isinstance(msg_obj, dict):
                        raw_msg = msg_obj.get("content")
                        if isinstance(raw_msg, str):
                            content = raw_msg
                        elif isinstance(raw_msg, list):
                            text_chunks = [
                                part.get("text", "")
                                for part in raw_msg
                                if isinstance(part, dict) and isinstance(part.get("text"), str)
                            ]
                            content = "\n".join(text_chunks)

        if not content.strip():
            raise PromptLlmError("外接模型返回内容为空，请检查模型兼容性或额度。", status_code=502)
        return content.strip(), eff_model

    def test_connection(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> tuple[bool, str, int, str]:
        """发送轻量连通性测试请求，返回 (ok, used_model, latency_ms, message)。"""
        eff_url, eff_key, eff_model, timeout_s = self._resolve_credentials(
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
        if not eff_url:
            raise PromptLlmError("请先填写外接模型 API Base URL。", status_code=422)

        t0 = time.monotonic()
        _, resolved_model = self._call_chat_completion(
            base_url=eff_url,
            api_key=eff_key,
            model=eff_model,
            timeout_s=min(timeout_s, 20.0),
            system_prompt="Reply with OK only.",
            user_content="ping",
            max_tokens=16,
        )
        latency_ms = int((time.monotonic() - t0) * 1000)
        return (
            True,
            resolved_model,
            latency_ms,
            f"连接成功（模型：{resolved_model}，耗时 {latency_ms} ms）。",
        )

    def enhance(
        self,
        prompt: str,
        *,
        mode: str = "image_t2i",
        language: str = "auto",
        scene_context: PromptSceneContext | None = None,
        visual_inputs: tuple[tuple[str, str], ...] = (),
    ) -> PromptEnhanceResult:
        """单次会话提示词润色：按场景加载官方 H3 Skill + 实时参数 + 多模态缩略图，返回正/负面词。"""
        cleaned = prompt.strip()
        if not cleaned:
            return PromptEnhanceResult(
                enhanced_prompt="",
                negative_prompt="",
                used_model=False,
                model_name=None,
                note="输入提示词为空。",
            )

        ctx = scene_context or PromptSceneContext(mode=mode)
        with self._lock:
            rec = self._record

        bundle = self._skills.resolve(
            ctx,
            follow_input_language=rec.follow_input_language,
            requested_language=language,
        )

        if not rec.enabled or not rec.base_url.strip():
            return PromptEnhanceResult(
                enhanced_prompt=build_rule_enhanced_prompt(cleaned, mode, language),
                negative_prompt="",
                used_model=False,
                model_name=None,
                scene_id=bundle.scene_id,
                scene_label=bundle.scene_label,
                skills_used=bundle.skill_names,
                note="尚未配置外接润色模型，已使用内置 H3 规则完成润色。",
            )

        validated_visuals: list[tuple[str, str]] = []
        for label, data_url in visual_inputs:
            trimmed_url = data_url.strip()
            if not trimmed_url.startswith("data:image/") or ";base64," not in trimmed_url:
                raise PromptLlmError(
                    f"参考图 {label} 编码格式无效，仅支持 data:image/*;base64 缩略图。",
                    status_code=422,
                )
            validated_visuals.append((label.strip() or "Reference Image", trimmed_url))

        base_user_text = f"{bundle.user_context_block}\n\n[User Original Prompt]\n{cleaned}"
        user_content: str | list[dict[str, Any]]
        if validated_visuals:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": base_user_text}]
            for label, data_url in validated_visuals:
                content_parts.append(
                    {"type": "text", "text": f"Attached reference visual — {label}:"}
                )
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url, "detail": "auto"},
                    }
                )
            user_content = content_parts
        else:
            user_content = base_user_text

        raw_output, used_model_name = self._call_chat_completion(
            base_url=rec.base_url,
            api_key=rec.api_key,
            model=rec.model,
            timeout_s=rec.timeout_s,
            system_prompt=bundle.system_prompt,
            user_content=user_content,
            has_visual_inputs=bool(validated_visuals),
            max_tokens=1600,
        )
        enhanced, negative_prompt = _parse_enhance_json_output(
            raw_output,
            supports_negative_prompt=bundle.supports_negative_prompt,
        )
        if not enhanced:
            raise PromptLlmError("外接模型返回的有效提示词为空。", status_code=502)

        vision_note = f"（含 {len(validated_visuals)} 张视觉参考）" if validated_visuals else ""
        return PromptEnhanceResult(
            enhanced_prompt=enhanced,
            negative_prompt=negative_prompt,
            used_model=True,
            model_name=used_model_name,
            scene_id=bundle.scene_id,
            scene_label=bundle.scene_label,
            skills_used=bundle.skill_names,
            note=f"已按 {bundle.scene_label} 规范通过 {used_model_name} 完成润色{vision_note}。",
        )
