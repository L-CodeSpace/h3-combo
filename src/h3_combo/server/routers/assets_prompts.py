from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from h3_combo.config import EngineMode
from h3_combo.pipelines import PromptLlmError, extract_video_frame
from h3_combo.pipelines.prompt_llm import PromptCallContext
from h3_combo.scheduler import ArtifactNotFoundError, JobNotFoundError
from h3_combo.server.deps import (
    ClientIdentityDep,
    ContainerDep,
    require_admin_when_configured,
)
from h3_combo.server.schemas import (
    ArtifactToAssetRequest,
    AssetRecord,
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

MAX_UPLOAD_BYTES = 256 * 1024 * 1024  # 256 MiB
_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB


@router.post(
    "/assets/upload",
    response_model=AssetRecord,
    status_code=status.HTTP_201_CREATED,
    operation_id="uploadReferenceAsset",
    summary="上传参考图片、视频或音频素材（供 FL2VA、Ref2VA 与 Ideogram 4.6 使用）",
    tags=["素材上传"],
)
def upload_reference_asset(
    container: ContainerDep,
    file: Annotated[
        UploadFile,
        File(
            description=(
                "待上传的参考图片（PNG/JPG/WebP）、参考视频（MP4/MOV/WebM）"
                "或参考音频（WAV/MP3/FLAC/M4A）。"
            )
        ),
    ],
) -> AssetRecord:
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = file.file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_BYTES:
            max_mib = MAX_UPLOAD_BYTES // (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"上传文件超过单文件大小上限（最大 {max_mib} MiB）。",
            )
        chunks.append(chunk)
    if total_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="上传文件内容为空。",
        )
    data = b"".join(chunks)
    return container.assets.save_bytes(
        filename=file.filename or "upload.bin",
        content_type=file.content_type or "application/octet-stream",
        data=data,
    )


@router.get(
    "/assets/{asset_id}",
    operation_id="getReferenceAsset",
    summary="获取已上传或由产物抽取的参考素材文件（如视频尾帧 PNG）",
    tags=["素材上传"],
)
def get_reference_asset(
    asset_id: str,
    container: ContainerDep,
) -> FileResponse:
    try:
        record, path = container.assets.resolve_record_and_path(asset_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return FileResponse(
        path=path,
        media_type=record.content_type,
        filename=record.filename,
    )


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
    identity: ClientIdentityDep,
) -> AssetRecord:
    try:
        container.queue.assert_job_access(
            body.job_id,
            owner_id=identity.user_id,
            is_admin=identity.is_admin,
        )
        if body.source == "reference":
            src_path, content_type = container.queue.resolve_reference_path(
                body.job_id,
                body.filename,
            )
        else:
            src_path, content_type = container.queue.resolve_artifact_path(
                body.job_id,
                body.filename,
            )
    except (JobNotFoundError, ArtifactNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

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
                allow_mock=container.hardware.effective_engine == EngineMode.MOCK,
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
    identity: ClientIdentityDep,
) -> PromptLlmConfigPublic:
    require_admin_when_configured(container, identity)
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
    identity: ClientIdentityDep,
    body: PromptLlmModelsRequest | None = None,
) -> PromptLlmModelsResponse:
    require_admin_when_configured(container, identity)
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
    identity: ClientIdentityDep,
    body: PromptLlmTestRequest | None = None,
) -> PromptLlmTestResponse:
    require_admin_when_configured(container, identity)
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
    call_ctx = PromptCallContext(
        mode=body.mode,
        feature_id=body.feature_id,
        target_model=body.target_model,
        video_mode=body.video_mode,
        width=body.width,
        height=body.height,
        duration_sec=body.duration_sec,
        steps=body.steps,
        generate_audio=body.generate_audio,
        audio_mode=body.audio_mode,
        has_first_frame=body.has_first_frame,
        has_last_frame=body.has_last_frame,
        ref_image_count=body.ref_image_count,
        ref_video_count=body.ref_video_count,
        ref_audio_count=body.ref_audio_count,
        remove_background=body.remove_background,
        native_rgba=body.native_rgba,
        has_canvas=body.has_canvas,
        has_mask=body.has_mask,
        denoise=body.denoise,
        facefix=body.facefix,
        recipe=body.recipe,
        visual_labels=tuple(item.label for item in body.visual_inputs),
    )
    visual_pairs = tuple((item.label, item.data_url) for item in body.visual_inputs)
    try:
        res = container.prompt_llm.enhance(
            body.prompt,
            mode=body.mode,
            language=body.language,
            call_context=call_ctx,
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
        note=res.note,
    )
