from __future__ import annotations

import hmac
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, Header, HTTPException, Request, status

from h3_combo.catalog import FEATURES, FeatureId
from h3_combo.config import EngineMode
from h3_combo.server.schemas import (
    ImageEditRequest,
    ImageGenerateRequest,
    LoraAdapterSpec,
)
from h3_combo.server.state import AppContainer

_VALID_USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def get_container(request: Request) -> AppContainer:
    """依赖注入函数：获取由 lifespan 托管的应用运行时容器。"""
    container: AppContainer = request.app.state.container
    return container


ContainerDep = Annotated[AppContainer, Depends(get_container)]


@contextmanager
def model_admission(container: AppContainer, *, tela: bool = False) -> Iterator[None]:
    """串行化测试和模型操作的准入检查与入队，不在加载、下载或推理期间持锁。"""
    with container.admission_lock:
        if container.queue.benchmark_active:
            raise HTTPException(status.HTTP_409_CONFLICT, "正在执行对比测试，请稍后再试。")
        if not tela:
            if container.queue.tela_active:
                raise HTTPException(409, "Tela 视频正在生成或排队，请完成后再切换模型。")
            container.queue.release_idle_tela()
        yield


@dataclass(frozen=True)
class ClientIdentity:
    """从请求头解析出的客户端用户标识与管理员密钥校验结果。"""

    user_id: str | None
    is_admin: bool
    admin_secret_invalid: bool


def _normalize_user_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or not _VALID_USER_ID_RE.match(cleaned):
        return None
    return cleaned


def get_client_identity(
    container: ContainerDep,
    x_h3_user_id: Annotated[str | None, Header(alias="X-H3-User-Id")] = None,
    x_h3_admin_secret: Annotated[str | None, Header(alias="X-H3-Admin-Secret")] = None,
) -> ClientIdentity:
    """解析多用户 ID 与管理员密钥（使用恒定时间比对，留空配置时永不放行管理员视角）。"""
    user_id = _normalize_user_id(x_h3_user_id)
    configured_secret = container.settings.admin_secret.strip()
    provided_secret = (x_h3_admin_secret or "").strip()

    if configured_secret and provided_secret:
        if hmac.compare_digest(
            provided_secret.encode("utf-8"),
            configured_secret.encode("utf-8"),
        ):
            return ClientIdentity(
                user_id=user_id,
                is_admin=True,
                admin_secret_invalid=False,
            )
        return ClientIdentity(
            user_id=user_id,
            is_admin=False,
            admin_secret_invalid=True,
        )

    return ClientIdentity(
        user_id=user_id,
        is_admin=False,
        admin_secret_invalid=bool(provided_secret),
    )


ClientIdentityDep = Annotated[ClientIdentity, Depends(get_client_identity)]


def ensure_cuda_feature_supported(container: AppContainer, feature_id: FeatureId) -> None:
    """在真实 CUDA 模式下拦截上游尚未支持的功能，避免白下权重或必挂。"""
    spec = FEATURES[feature_id]
    if container.hardware.effective_engine == EngineMode.CUDA and not spec.cuda_supported:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=spec.unsupported_reason or f"功能 '{spec.display_name}' 暂未支持。",
        )


def resolve_assets_or_404(container: AppContainer, asset_ids: tuple[str, ...]) -> list[str]:
    paths: list[str] = []
    for aid in asset_ids:
        try:
            paths.append(str(container.assets.resolve_path(aid)))
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"未找到上传素材 '{aid}'，请先调用 POST /assets/upload 上传。",
            ) from exc
    return paths


def resolve_image_feature_and_validate(
    body: ImageGenerateRequest | ImageEditRequest,
    *,
    is_edit: bool,
    ref_count: int,
) -> tuple[FeatureId, str]:
    """解析图像任务目标功能并校验各模型专属能力边界（RGBA / 坐标框 / 参考数）。"""
    allowed_image_features = (
        FeatureId.IMAGE_T2I,
        FeatureId.IMAGE_EDIT,
        FeatureId.IMAGE_QWEN_21,
        FeatureId.IMAGE_QWEN_21_TURBO,
        FeatureId.IMAGE_FLUX3_KLEIN,
    )
    if body.model_variant is not None:
        if body.model_variant not in allowed_image_features:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "model_variant 必须为有效的图像模型（image_t2i / image_edit / "
                    "image_qwen_21 / image_qwen_21_turbo / image_flux3_klein）。"
                ),
            )
        target_feature = body.model_variant
        if is_edit and target_feature == FeatureId.IMAGE_T2I:
            target_feature = FeatureId.IMAGE_EDIT
    else:
        target_feature = FeatureId.IMAGE_EDIT if is_edit else FeatureId.IMAGE_T2I

    is_qwen = target_feature in (FeatureId.IMAGE_QWEN_21, FeatureId.IMAGE_QWEN_21_TURBO)
    is_flux3 = target_feature == FeatureId.IMAGE_FLUX3_KLEIN

    if (body.transparent_background or body.qwen_layer_mode != "none") and not is_qwen:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="原生透明通道（RGBA）与图层抠图模式仅适用于 Qwen-Image 2.1 / 2.1 Turbo。",
        )

    if body.qwen_layer_mode == "extract_subject" and ref_count == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="主体一键抠图模式请先上传至少 1 张参考图片。",
        )

    if body.bounding_boxes and not is_flux3:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="0–1000 坐标框精准排版与局部编辑仅适用于 FLUX.3 Image Klein 模型。",
        )

    if (is_qwen or is_flux3) and ref_count > 10:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Qwen-Image 2.1 与 FLUX.3 Image Klein 最多支持同时传入 10 张参考图片。",
        )

    prompt_clean = body.prompt.strip()
    if not prompt_clean:
        if body.qwen_layer_mode == "extract_subject":
            prompt_clean = "提取图中的核心主体，完整去除背景并保留清晰透明边缘。"
        elif body.bounding_boxes:
            prompt_clean = "按指定坐标框布局精准编辑画面，框外其余区域保持原样不变。"
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="请填写画面或编辑描述提示词。",
            )

    if body.style_preset and body.style_preset.strip():
        prompt_clean = f"{prompt_clean}。画面风格：{body.style_preset.strip()}"

    return target_feature, prompt_clean


def resolve_loras_or_404(
    container: AppContainer,
    loras: tuple[LoraAdapterSpec, ...],
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for spec in loras:
        repo_or_path = spec.repo_or_path.strip()
        weight_name = spec.weight_name
        if repo_or_path.startswith("asset:"):
            asset_id = repo_or_path[len("asset:") :].strip()
            try:
                local_path = container.assets.resolve_path(asset_id)
            except KeyError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"未找到上传的 LoRA 文件 '{asset_id}'，请重新上传。",
                ) from exc
            repo_or_path = str(local_path)
            if not weight_name:
                weight_name = local_path.name
        resolved.append(
            {
                "repo_or_path": repo_or_path,
                "weight_name": weight_name,
                "scale": spec.scale,
            }
        )
    return resolved


def build_image_job_payload(
    container: AppContainer,
    body: ImageGenerateRequest | ImageEditRequest,
    *,
    target_feature: FeatureId,
    prompt_clean: str,
    ref_paths: list[str] | None = None,
) -> dict[str, Any]:
    spec = FEATURES[target_feature]
    mask_img_path = (
        resolve_assets_or_404(container, (body.mask_image_asset_id,))[0]
        if body.mask_image_asset_id
        else None
    )
    resolved_loras = resolve_loras_or_404(container, body.loras)
    effective_transparent = body.transparent_background or body.qwen_layer_mode in (
        "rgba_generate",
        "extract_subject",
    )
    payload: dict[str, Any] = {
        "prompt": prompt_clean,
        "negative_prompt": body.negative_prompt,
        "transparent_background": effective_transparent,
        "qwen_layer_mode": body.qwen_layer_mode,
        "poster_text": body.poster_text.strip(),
        "bounding_boxes": [b.model_dump() for b in body.bounding_boxes],
        "style_preset": body.style_preset,
        "mask_image_path": mask_img_path,
        "loras": resolved_loras,
        "width": body.width,
        "height": body.height,
        "steps": body.steps if body.steps is not None else spec.default_steps,
        "guidance_scale": (
            body.guidance_scale if body.guidance_scale is not None else spec.default_guidance_scale
        ),
        "creativity": round(float(body.creativity), 3),
        "seed": body.seed,
    }
    if ref_paths:
        payload["reference_image_paths"] = ref_paths
    return payload
