from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from h3_combo.pipelines import PromptLlmError, extract_video_frame
from h3_combo.prompts import PromptSceneContext
from h3_combo.scheduler import ArtifactNotFoundError, JobNotFoundError
from h3_combo.server.deps import ContainerDep
from h3_combo.server.lora_presets import discover_lora_presets
from h3_combo.server.schemas import (
    ArtifactToAssetRequest,
    AssetRecord,
    LoraPresetInfo,
    PromptEnhanceRequest,
    PromptEnhanceResponse,
    PromptLlmConfigPublic,
    PromptLlmConfigUpdateRequest,
    PromptLlmModelsRequest,
    PromptLlmModelsResponse,
    PromptLlmTestRequest,
    PromptLlmTestResponse,
)

router = APIRouter()


@router.post(
    "/assets/upload",
    response_model=AssetRecord,
    status_code=status.HTTP_201_CREATED,
    operation_id="uploadReferenceAsset",
    summary="上传参考图片/视频/音频素材",
    tags=["素材上传"],
)
def upload_reference_asset(
    container: ContainerDep,
    file: Annotated[UploadFile, File(description="待上传的参考图片、视频或音频文件。")],
) -> AssetRecord:
    """上传参考素材并返回独立 asset_id，供图生视频、首尾帧、多图或 Ref2VA 编辑引用。"""
    data = file.file.read()
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="上传文件内容为空。",
        )
    return container.assets.save_bytes(
        filename=file.filename or "upload.bin",
        content_type=file.content_type or "application/octet-stream",
        data=data,
    )


@router.post(
    "/assets/upload-lora",
    response_model=AssetRecord,
    status_code=status.HTTP_201_CREATED,
    operation_id="uploadLoraWeights",
    summary="上传自定义 LoRA 权重文件（.safetensors）",
    tags=["素材上传"],
)
def upload_lora_weights(
    container: ContainerDep,
    file: Annotated[UploadFile, File(description="待上传的 .safetensors LoRA 权重文件。")],
) -> AssetRecord:
    """上传用户自定义 LoRA 权重文件，返回 asset_id（提交任务时以 asset:<id> 引用）。"""
    fname = file.filename or ""
    if not fname.lower().endswith(".safetensors"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="仅支持上传 .safetensors 格式的 LoRA 权重文件。",
        )
    data = file.file.read()
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="上传的 LoRA 文件内容为空。",
        )
    return container.assets.save_bytes(
        filename=fname,
        content_type="application/octet-stream",
        data=data,
    )


@router.get(
    "/loras/presets",
    response_model=list[LoraPresetInfo],
    operation_id="listLoraPresets",
    summary="获取内置精选及本地目录（H3_LORA_DIR）LoRA 插件清单",
    tags=["任务提交"],
)
def list_lora_presets(container: ContainerDep) -> list[LoraPresetInfo]:
    """返回面向视频/图片创作者精选的官方、社区及本地扫描到的 LoRA 插件列表。"""
    return discover_lora_presets(container.settings.lora_dir)


@router.post(
    "/assets/from-artifact",
    response_model=AssetRecord,
    status_code=status.HTTP_201_CREATED,
    operation_id="createAssetFromArtifact",
    summary="零上传将已有任务产物转为参考素材（支持视频首/尾帧抽取）",
    tags=["素材上传"],
)
def create_asset_from_artifact(
    body: ArtifactToAssetRequest,
    container: ContainerDep,
) -> AssetRecord:
    """无需重新上传，直接复用服务端已有任务产物或抽取视频尾帧用于续写。"""
    try:
        src_path, content_type = container.queue.resolve_artifact_path(
            body.job_id,
            body.filename,
        )
    except (JobNotFoundError, ArtifactNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    if body.extract_frame != "none":
        thumb_fallback = src_path.parent / "thumb.webp"
        with tempfile.TemporaryDirectory() as tmp_dir:
            frame_name = f"{body.job_id[:8]}_{body.extract_frame}_frame.png"
            out_frame = Path(tmp_dir) / frame_name
            extract_video_frame(
                src_path,
                out_frame,
                position=body.extract_frame,
                fallback_image_path=thumb_fallback if thumb_fallback.is_file() else None,
            )
            return container.assets.save_file_copy(
                out_frame,
                filename=frame_name,
                content_type="image/png",
            )

    return container.assets.save_file_copy(
        src_path,
        filename=f"{body.job_id[:8]}_{src_path.name}",
        content_type=content_type,
    )


@router.get(
    "/prompts/llm-config",
    response_model=PromptLlmConfigPublic,
    operation_id="getPromptLlmConfig",
    summary="查询全局共享的外接提示词润色模型配置（脱敏）",
    tags=["任务提交"],
)
def get_prompt_llm_config(container: ContainerDep) -> PromptLlmConfigPublic:
    """返回后端持久化保存的全局外接润色模型状态（API Key 仅返回脱敏掩码）。"""
    return container.prompt_llm.get_public_config()


@router.put(
    "/prompts/llm-config",
    response_model=PromptLlmConfigPublic,
    operation_id="updatePromptLlmConfig",
    summary="保存全局共享的外接提示词润色模型配置",
    tags=["任务提交"],
)
def update_prompt_llm_config(
    body: PromptLlmConfigUpdateRequest,
    container: ContainerDep,
) -> PromptLlmConfigPublic:
    """将 URL、API Key 与模型名称保存到后端文件，所有用户全局共用。"""
    try:
        return container.prompt_llm.update_config(
            enabled=body.enabled,
            base_url=body.base_url,
            model=body.model,
            api_key=body.api_key,
            clear_api_key=body.clear_api_key,
            follow_input_language=body.follow_input_language,
            timeout_s=body.timeout_s,
        )
    except PromptLlmError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post(
    "/prompts/llm-config/models",
    response_model=PromptLlmModelsResponse,
    operation_id="listPromptLlmModels",
    summary="拉取外接模型服务的可用模型列表",
    tags=["任务提交"],
)
def list_prompt_llm_models(
    container: ContainerDep,
    body: PromptLlmModelsRequest | None = None,
) -> PromptLlmModelsResponse:
    """代理请求 OpenAI 兼容 `/models` 接口，辅助用户选择外接模型名称。"""
    req = body or PromptLlmModelsRequest()
    try:
        models = container.prompt_llm.list_remote_models(
            base_url=req.base_url,
            api_key=req.api_key,
        )
        return PromptLlmModelsResponse(models=tuple(models))
    except PromptLlmError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post(
    "/prompts/llm-config/test",
    response_model=PromptLlmTestResponse,
    operation_id="testPromptLlmConfig",
    summary="测试外接提示词润色模型连通性",
    tags=["任务提交"],
)
def test_prompt_llm_config(
    container: ContainerDep,
    body: PromptLlmTestRequest | None = None,
) -> PromptLlmTestResponse:
    """发送轻量测试请求验证 URL、API Key 与模型可用性。"""
    req = body or PromptLlmTestRequest()
    try:
        ok, model_name, latency_ms, message = container.prompt_llm.test_connection(
            base_url=req.base_url,
            api_key=req.api_key,
            model=req.model,
        )
        return PromptLlmTestResponse(
            ok=ok,
            model=model_name,
            latency_ms=latency_ms,
            message=message,
        )
    except PromptLlmError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post(
    "/prompts/enhance",
    response_model=PromptEnhanceResponse,
    operation_id="enhancePrompt",
    summary="提示词一键润色扩写（优先外接模型，未配置时回退内置规则）",
    tags=["任务提交"],
)
def enhance_prompt(
    body: PromptEnhanceRequest,
    container: ContainerDep,
) -> PromptEnhanceResponse:
    """按所选模型、参数与视觉素材动态装配官方 H3 Skill，单次会话返回正/负面提示词。"""
    scene_ctx = PromptSceneContext(
        mode=body.mode,
        feature_id=body.feature_id,
        width=body.width,
        height=body.height,
        duration_sec=body.duration_sec,
        generate_audio=body.generate_audio,
        has_first_frame=body.has_first_frame,
        has_last_frame=body.has_last_frame,
        has_mask=body.has_mask,
        ref_image_count=body.ref_image_count,
        ref_video_count=body.ref_video_count,
        ref_audio_count=body.ref_audio_count,
        existing_negative_prompt=body.existing_negative_prompt,
        visual_labels=tuple(item.label for item in body.visual_inputs),
    )
    visual_pairs = tuple((item.label, item.data_url) for item in body.visual_inputs)
    try:
        res = container.prompt_llm.enhance(
            body.prompt,
            mode=body.mode,
            language=body.language,
            scene_context=scene_ctx,
            visual_inputs=visual_pairs,
        )
    except PromptLlmError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return PromptEnhanceResponse(
        original_prompt=body.prompt,
        enhanced_prompt=res.enhanced_prompt,
        negative_prompt=res.negative_prompt,
        used_model=res.used_model,
        model_name=res.model_name,
        scene_id=res.scene_id,
        scene_label=res.scene_label,
        skills_used=res.skills_used,
        note=res.note,
    )
