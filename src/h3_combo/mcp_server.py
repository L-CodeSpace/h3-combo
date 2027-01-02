"""Zero-extra-dependency stdio JSON-RPC 2.0 MCP Server for H3-Combo.

Uses only Python stdlib + httpx to expose H3-Combo's HTTP API as standard MCP tools
(protocolVersion "2024-11-05") for Claude Desktop, Cursor, Windsurf, and other MCP clients.

Environment variables:
    H3_COMBO_URL: Base URL of the H3-Combo server (default: http://127.0.0.1:8000).
    H3_OWNER_ID: Optional user identifier sent via X-H3-User-Id header.
    H3_ADMIN_SECRET: Optional admin secret sent via X-H3-Admin-Secret header.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
from typing import Any, TextIO
from urllib.parse import quote

import httpx

from h3_combo import APP_VERSION
from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe
from h3_combo.model_registry import MODEL_REGISTRY_BY_MODEL_ID

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "h3-combo-mcp"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"

_JSONRPC_PARSE_ERROR = -32700
_JSONRPC_INVALID_REQUEST = -32600
_JSONRPC_METHOD_NOT_FOUND = -32601
_JSONRPC_INVALID_PARAMS = -32602
_JSONRPC_INTERNAL_ERROR = -32603


def _server_version() -> str:
    try:
        return importlib.metadata.version("h3-combo")
    except importlib.metadata.PackageNotFoundError:
        return APP_VERSION


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "h3_status",
        "description": (
            "Query H3-Combo live runtime status: GPU hardware, VRAM/RAM usage, "
            "currently resident Tela model (for zero-reload reuse), and live queue ETA."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_generate_image",
        "description": (
            "Submit 1..10 image generation/editing jobs across MiniMax H3-Image (INT8/INT4, "
            "1..8 <Picture 1..8> refs, mask inpainting & FaceFix, optional Ostris 2D VAE), "
            "FLUX 3 Klein (ungated 4-bit 6.2G, 1..8 ref edit), Qwen-Image 2.1 Turbo (ungated "
            "4-bit 10.7G, 1..8 ref edit, native RGBA), Krea-2-Turbo (ungated 4-bit 10.2G, "
            "8-step photorealistic T2I), and Ideogram 4.6 dev (gated, 1..4 refs + inpainting). "
            "Supports Dynamic Prompts and optional ONNX RGBA transparent PNG cutout."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 16000,
                    "description": (
                        "Positive prompt or Dynamic Prompts template (up to 16000 chars; "
                        "each expanded prompt must be 1..4000 chars)."
                    ),
                },
                "model": {
                    "type": "string",
                    "enum": [
                        "tela-image",
                        "tela-image-w4a8",
                        "flux-3-klein",
                        "qwen-image-2.1-turbo",
                        "krea-2-turbo",
                        "ideogram-4.6",
                    ],
                    "description": (
                        "Shorthand image model family (ignored if explicit 'recipe' is provided)."
                    ),
                },
                "decoder": {
                    "type": "string",
                    "enum": ["h3-image-fp16", "ostris-vae"],
                    "description": "Optional H3-Image 2D VAE selector ('ostris-vae' recommended).",
                },
                "width": {
                    "type": "integer",
                    "minimum": 256,
                    "maximum": 4736,
                    "default": 1024,
                    "description": (
                        "Output width in px (multiple of 32 for H3-Image, "
                        "16 for Ideogram/Diffusers)."
                    ),
                },
                "height": {
                    "type": "integer",
                    "minimum": 256,
                    "maximum": 4736,
                    "default": 1024,
                    "description": (
                        "Output height in px (multiple of 32 for H3-Image, "
                        "16 for Ideogram/Diffusers)."
                    ),
                },
                "count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "default": 1,
                    "description": "Batch count (1..10 independent images).",
                },
                "seed": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Base random seed (default 42).",
                },
                "steps": {
                    "type": "integer",
                    "minimum": 4,
                    "maximum": 50,
                    "description": (
                        "Denoising steps (H3-Image fixed 6; Ideogram 4..24; FLUX 3/Qwen 2.1 4..50)."
                    ),
                },
                "dynamic_prompts": {
                    "type": "boolean",
                    "default": True,
                    "description": "Enable Dynamic Prompts expansion (default true).",
                },
                "dynamic_prompt_mode": {
                    "type": "string",
                    "enum": ["random", "combinatorial"],
                    "default": "random",
                    "description": "Dynamic Prompts expansion mode: 'random' or 'combinatorial'.",
                },
                "remove_background": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Run inline ONNX cutout after generation to also produce transparent PNG."
                    ),
                },
                "native_rgba": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Qwen-Image 2.1 only: enable native 64ch RGBA transparent PNG output "
                        "(preserves translucent edges without post-hoc ONNX matting)."
                    ),
                },
                "matting_model": {
                    "type": "string",
                    "enum": ["ben2", "birefnet"],
                    "default": "ben2",
                    "description": (
                        "ONNX matting model when remove_background=true: 'ben2' or 'birefnet'."
                    ),
                },
                "reference_asset_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 8,
                    "description": "Up to 8 reference image asset IDs (up to 4 for Ideogram 4.6).",
                },
                "match_ref_size": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Match output dimensions to the first reference image (Ideogram/Diffusers)."
                    ),
                },
                "canvas_asset_id": {
                    "type": "string",
                    "description": (
                        "H3-Image / Ideogram 4.6 base canvas image asset ID for img2img/inpaint."
                    ),
                },
                "mask_asset_id": {
                    "type": "string",
                    "description": "Optional B&W mask image asset ID (white=repaint, black=keep).",
                },
                "denoise": {
                    "type": "number",
                    "minimum": 0.01,
                    "maximum": 1.0,
                    "default": 1.0,
                    "description": "Denoising strength (0..1] when canvas_asset_id is provided.",
                },
                "mask_feather": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 64,
                    "default": 8,
                    "description": "Mask edge feather radius in px (0..64).",
                },
                "mask_invert": {
                    "type": "boolean",
                    "default": False,
                    "description": "Invert mask region (:invert).",
                },
                "facefix": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Enable FaceFix high-res crop refinement (requires canvas + mask)."
                    ),
                },
                "variation_strength": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                    "description": (
                        "Variation strength (0=lock seed, 100=random creative, 1..99=H3 SLERP)."
                    ),
                },
                "variation_seed": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional variation seed.",
                },
                "recipe": {
                    "type": "object",
                    "description": "Optional explicit ImageRecipe override object.",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_generate_video",
        "description": (
            "Submit 1..4 video generation jobs across MiniMax-H3 Tela ('t2v', 'fl2va', 'ref2va', "
            "'remake', 'extend', 'dub') and Alibaba/Qwen Wan 2.2 A14B Diffusers 4-bit "
            "(model='wan2.2-t2v-a14b' or 'wan2.2-i2v-a14b', 16fps silent MP4 with LightX2V "
            "4/8-step or native CFG)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 16000,
                    "description": (
                        "Positive prompt or Dynamic Prompts template. In ref2va/remake mode, "
                        "reference assets via <Picture 1..8>, <Video 1..4>, <Audio 1..4>."
                    ),
                },
                "model": {
                    "type": "string",
                    "enum": [
                        "tela-int8",
                        "tela-w4a8",
                        "tela-ref2va-int8",
                        "tela-ref2va-w4a8",
                        "tela-ref2va-singularity-v3",
                        "wan2.2-t2v-a14b",
                        "wan2.2-i2v-a14b",
                    ],
                    "description": (
                        "Optional shorthand video model family (ignored if explicit 'recipe' is "
                        "provided). Use 'wan2.2-t2v-a14b' or 'wan2.2-i2v-a14b' for Wan 2.2 A14B."
                    ),
                },
                "mode": {
                    "type": "string",
                    "enum": ["t2v", "fl2va", "ref2va", "remake", "extend", "dub"],
                    "default": "t2v",
                    "description": (
                        "Video mode: 't2v', 'fl2va', 'ref2va', 'remake', 'extend', or 'dub'."
                    ),
                },
                "resolution": {
                    "type": "string",
                    "enum": ["480p", "720p"],
                    "description": (
                        "Shortcut resolution ('480p' or '720p') when width/height are omitted."
                    ),
                },
                "width": {
                    "type": "integer",
                    "minimum": 256,
                    "maximum": 1920,
                    "description": (
                        "Explicit width in px (multiple of 32 for Tela H3, 16 for Wan 2.2)."
                    ),
                },
                "height": {
                    "type": "integer",
                    "minimum": 256,
                    "maximum": 1920,
                    "description": (
                        "Explicit height in px (multiple of 32 for Tela H3, 16 for Wan 2.2)."
                    ),
                },
                "duration_sec": {
                    "type": "number",
                    "minimum": 2.0,
                    "maximum": 15.0,
                    "default": 5.0,
                    "description": (
                        "Video duration in seconds (3..15 for Tela H3; 2..6 for Wan 2.2)."
                    ),
                },
                "count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4,
                    "default": 1,
                    "description": "Batch count (1..4 videos).",
                },
                "seed": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Base random seed (default 42).",
                },
                "steps": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": (
                        "Optional denoising steps override (Wan 2.2 native supports up to 50)."
                    ),
                },
                "negative_prompt": {
                    "type": "string",
                    "maxLength": 2000,
                    "description": "Wan 2.2 native CFG mode only: negative prompt.",
                },
                "guidance_scale": {
                    "type": "number",
                    "minimum": 0.5,
                    "maximum": 15.0,
                    "description": (
                        "Wan 2.2 high-noise CFG scale (default 1.0 Lightning / 4.0 native)."
                    ),
                },
                "guidance_scale_2": {
                    "type": "number",
                    "minimum": 0.5,
                    "maximum": 15.0,
                    "description": (
                        "Wan 2.2 low-noise CFG scale (default 1.0 Lightning / 3.0 native)."
                    ),
                },
                "generate_audio": {
                    "type": "boolean",
                    "default": True,
                    "description": "Generate synchronized 32kHz stereo audio track.",
                },
                "audio_mode": {
                    "type": "string",
                    "enum": ["auto", "generate", "forced", "none"],
                    "default": "auto",
                    "description": "Audio strategy: 'auto', 'generate', 'forced', or 'none'.",
                },
                "dynamic_prompts": {
                    "type": "boolean",
                    "default": True,
                    "description": "Enable Dynamic Prompts expansion (default true).",
                },
                "dynamic_prompt_mode": {
                    "type": "string",
                    "enum": ["random", "combinatorial"],
                    "default": "random",
                    "description": "Dynamic Prompts expansion mode: 'random' or 'combinatorial'.",
                },
                "first_frame_asset_id": {
                    "type": "string",
                    "description": "fl2va mode: required first-frame image asset ID.",
                },
                "last_frame_asset_id": {
                    "type": "string",
                    "description": "fl2va mode: optional last-frame image asset ID.",
                },
                "reference_image_asset_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 8,
                    "description": "ref2va mode: up to 8 reference image asset IDs.",
                },
                "reference_video_asset_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 4,
                    "description": "ref2va mode: up to 4 reference video asset IDs.",
                },
                "reference_audio_asset_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 4,
                    "description": "ref2va mode: up to 4 reference audio asset IDs.",
                },
                "remake_pins": {
                    "type": "string",
                    "description": (
                        "remake mode: optional comma-separated anchor frame indices or 'none'."
                    ),
                },
                "extend_video_asset_id": {
                    "type": "string",
                    "description": "extend mode: source video asset ID to continue.",
                },
                "extend_anchor": {
                    "type": "string",
                    "enum": ["tail", "head"],
                    "default": "tail",
                    "description": "extend mode: continue from 'tail' or prepend before 'head'.",
                },
                "extend_soft": {
                    "type": "boolean",
                    "default": True,
                    "description": "extend mode: enable soft seam blending (:soft).",
                },
                "dub_video_asset_id": {
                    "type": "string",
                    "description": (
                        "dub mode: source video asset ID for lossless 32kHz AI audio dubbing."
                    ),
                },
                "canvas_video_asset_id": {
                    "type": "string",
                    "description": "Optional base video asset ID for localized video inpainting.",
                },
                "mask_asset_id": {
                    "type": "string",
                    "description": (
                        "Optional B&W mask image asset ID for localized video inpainting."
                    ),
                },
                "denoise": {
                    "type": "number",
                    "minimum": 0.01,
                    "maximum": 1.0,
                    "default": 1.0,
                    "description": "Denoising strength (0..1] when canvas_video_asset_id is set.",
                },
                "mask_feather": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 64,
                    "default": 8,
                    "description": "Mask feather radius in px.",
                },
                "mask_invert": {
                    "type": "boolean",
                    "default": False,
                    "description": "Invert mask region (:invert).",
                },
                "facefix": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enable video FaceFix refinement (requires canvas + mask).",
                },
                "variation_strength": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                    "description": "SLERP variation strength (0..100).",
                },
                "variation_seed": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional variation seed for SLERP interpolation.",
                },
                "recipe": {
                    "type": "object",
                    "description": "Optional explicit Tela VideoRecipe override object.",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_get_job",
        "description": (
            "Poll a job's live status, queue_position, queue_wait_seconds, "
            "estimated_load_seconds, eta_seconds, artifacts, and error details."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Target job ID returned by h3_generate_image or h3_generate_video."
                    ),
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_search_artifacts",
        "description": (
            "Search generated image and video artifacts by job_id, media_type, "
            "generation timestamp window (Unix seconds/ms or ISO-8601), or keyword query."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {
                    "type": "string",
                    "description": "Exact or prefix job ID filter.",
                },
                "media_type": {
                    "type": "string",
                    "enum": ["all", "image", "video"],
                    "default": "all",
                    "description": "Media type filter: 'all', 'image', or 'video'.",
                },
                "started_after": {
                    "type": "string",
                    "description": (
                        "Lower bound of generation start time (Unix seconds/ms or ISO-8601)."
                    ),
                },
                "started_before": {
                    "type": "string",
                    "description": (
                        "Upper bound of generation start time (Unix seconds/ms or ISO-8601)."
                    ),
                },
                "q": {
                    "type": "string",
                    "description": "Keyword search across job ID, prompt, and filename.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "default": 20,
                    "description": "Maximum number of artifacts to return (1..200).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Pagination offset.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_remove_background",
        "description": (
            "Run post-hoc zero-PyTorch ONNX CPU transparent PNG cutout on an existing image "
            "artifact, registering the RGBA PNG on the job while preserving the original."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Job ID owning the image artifact.",
                },
                "filename": {
                    "type": "string",
                    "minLength": 1,
                    "default": "output.png",
                    "description": "Target image artifact filename (default: 'output.png').",
                },
                "model": {
                    "type": "string",
                    "enum": ["ben2", "birefnet"],
                    "default": "ben2",
                    "description": (
                        "ONNX matting model: 'ben2' (fast) or 'birefnet' (fine hair/edges)."
                    ),
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_models",
        "description": (
            "List all 15 switchable image & video models sorted by VRAM -> RAM hot-park -> "
            "hybrid -> disk -> not_downloaded, with exact switch ETA."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_upscale_artifact",
        "description": (
            "Run standalone native Tela upscaling (SeedVR2 3B/7B x2 or RelayVSR x2/x4) "
            "on an existing image or video artifact."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "minLength": 1},
                "filename": {"type": "string", "minLength": 1, "default": "output.png"},
                "engine": {
                    "type": "string",
                    "enum": ["seedvr2_3b", "seedvr2_7b", "relayvsr_x2", "relayvsr_x4"],
                    "default": "seedvr2_3b",
                },
                "color_fix": {
                    "type": "string",
                    "enum": ["lab", "wavelet", "adain", "none"],
                    "default": "lab",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "h3_interpolate_video",
        "description": (
            "Run post-hoc zero-PyTorch ONNX GPU RIFE 4.25 Lite 2x interpolation (24fps -> 48fps) "
            "on an existing video artifact while preserving 32kHz stereo audio."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "minLength": 1},
                "filename": {"type": "string", "minLength": 1, "default": "output.mp4"},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
]

_TOOL_NAMES = frozenset(tool["name"] for tool in MCP_TOOLS)

_IMAGE_FORWARD_KEYS = (
    "prompt",
    "width",
    "height",
    "count",
    "seed",
    "steps",
    "dynamic_prompts",
    "dynamic_prompt_mode",
    "remove_background",
    "native_rgba",
    "matting_model",
    "reference_asset_ids",
    "match_ref_size",
    "canvas_asset_id",
    "mask_asset_id",
    "denoise",
    "mask_feather",
    "mask_invert",
    "facefix",
    "variation_strength",
    "variation_seed",
    "recipe",
)

_VIDEO_FORWARD_KEYS = (
    "prompt",
    "mode",
    "resolution",
    "width",
    "height",
    "duration_sec",
    "count",
    "seed",
    "steps",
    "negative_prompt",
    "guidance_scale",
    "guidance_scale_2",
    "generate_audio",
    "audio_mode",
    "dynamic_prompts",
    "dynamic_prompt_mode",
    "first_frame_asset_id",
    "last_frame_asset_id",
    "reference_image_asset_ids",
    "reference_video_asset_ids",
    "reference_audio_asset_ids",
    "remake_pins",
    "extend_video_asset_id",
    "extend_anchor",
    "extend_soft",
    "dub_video_asset_id",
    "canvas_video_asset_id",
    "mask_asset_id",
    "denoise",
    "mask_feather",
    "mask_invert",
    "facefix",
    "variation_strength",
    "variation_seed",
    "recipe",
)


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: Any = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_text_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = (
        payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


def _extract_http_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        body_text = resp.text.strip()
        return f"HTTP {resp.status_code}: {body_text or resp.reason_phrase}"
    if isinstance(data, dict) and "detail" in data:
        detail = data["detail"]
        detail_str = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False)
        return f"HTTP {resp.status_code}: {detail_str}"
    return f"HTTP {resp.status_code}: {json.dumps(data, ensure_ascii=False)}"


class H3ComboMcpServer:
    """Stdio JSON-RPC 2.0 MCP server bridging MCP tool calls to H3-Combo's REST API."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        owner_id: str | None = None,
        admin_secret: str | None = None,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        raw_url = base_url if base_url is not None else os.environ.get("H3_COMBO_URL", "")
        self.base_url = (raw_url.strip() or DEFAULT_BASE_URL).rstrip("/")
        raw_owner = owner_id if owner_id is not None else os.environ.get("H3_OWNER_ID", "")
        self.owner_id = raw_owner.strip() or None
        raw_secret = (
            admin_secret if admin_secret is not None else os.environ.get("H3_ADMIN_SECRET", "")
        )
        self.admin_secret = raw_secret.strip() or None

        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            headers: dict[str, str] = {"Accept": "application/json"}
            if self.owner_id:
                headers["X-H3-User-Id"] = self.owner_id
            if self.admin_secret:
                headers["X-H3-Admin-Secret"] = self.admin_secret
            self._client = httpx.Client(
                base_url=self.base_url,
                headers=headers,
                timeout=timeout_s,
                transport=transport,
            )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> H3ComboMcpServer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        resp = self._client.request(method, path, params=params, json=json_body)
        if resp.status_code >= 400:
            raise RuntimeError(_extract_http_error(resp))
        return resp.json()

    def _tool_status(self) -> dict[str, Any]:
        status_data = self._request_json("GET", "/system/status")
        live_queue: Any = None
        queue_resp = self._client.get("/system/queue")
        if queue_resp.status_code == 200:
            live_queue = queue_resp.json()
        elif queue_resp.status_code != 404:
            raise RuntimeError(_extract_http_error(queue_resp))

        queue_info = status_data.get("queue") if isinstance(status_data, dict) else None
        queue_dict = queue_info if isinstance(queue_info, dict) else {}
        return {
            "base_url": self.base_url,
            "hardware": status_data.get("hardware") if isinstance(status_data, dict) else None,
            "memory": status_data.get("memory") if isinstance(status_data, dict) else None,
            "resident_model": queue_dict.get("resident_model"),
            "tela_resident": queue_dict.get("tela_resident"),
            "tela_parked": queue_dict.get("tela_parked"),
            "running_feature": queue_dict.get("running_feature"),
            "total_queued": queue_dict.get("total_queued"),
            "estimated_queue_remaining_seconds": queue_dict.get(
                "estimated_queue_remaining_seconds"
            ),
            "activity": status_data.get("activity") if isinstance(status_data, dict) else None,
            "live_queue": live_queue,
        }

    def _tool_generate_image(self, args: dict[str, Any]) -> Any:
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("'prompt' must be a non-empty string.")
        payload: dict[str, Any] = {
            key: args[key] for key in _IMAGE_FORWARD_KEYS if key in args and args[key] is not None
        }
        if "recipe" not in payload:
            model_name = args.get("model")
            entry = (
                MODEL_REGISTRY_BY_MODEL_ID.get(str(model_name))
                if isinstance(model_name, str)
                else None
            )
            if entry is not None and isinstance(entry.recipe, ImageRecipe):
                recipe_dict = entry.recipe.model_dump()
                if entry.recipe.model in ("tela-image", "tela-image-w4a8") and args.get(
                    "decoder"
                ) in ("h3-image-fp16", "ostris-vae"):
                    recipe_dict["decoder"] = args["decoder"]
                payload["recipe"] = recipe_dict
            elif args.get("decoder") == "ostris-vae":
                base = MODEL_REGISTRY_BY_MODEL_ID["tela-image"].recipe.model_dump()
                base["decoder"] = "ostris-vae"
                payload["recipe"] = base
        return self._request_json("POST", "/jobs/image/tela", json_body=payload)

    def _tool_generate_video(self, args: dict[str, Any]) -> Any:
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("'prompt' must be a non-empty string.")
        payload: dict[str, Any] = {
            key: args[key] for key in _VIDEO_FORWARD_KEYS if key in args and args[key] is not None
        }
        if "recipe" not in payload:
            model_name = args.get("model")
            entry = (
                MODEL_REGISTRY_BY_MODEL_ID.get(str(model_name))
                if isinstance(model_name, str)
                else None
            )
            if entry is not None and isinstance(entry.recipe, VideoRecipe):
                payload["recipe"] = entry.recipe.model_dump()
                if entry.recipe.model == "wan2.2-i2v-a14b" and "mode" not in payload:
                    payload["mode"] = "fl2va"
                elif entry.recipe.model == "wan2.2-t2v-a14b" and "mode" not in payload:
                    payload["mode"] = "t2v"
        return self._request_json("POST", "/jobs/video/tela", json_body=payload)

    def _tool_get_job(self, args: dict[str, Any]) -> Any:
        job_id = args.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("'job_id' must be a non-empty string.")
        encoded_id = quote(job_id.strip(), safe="")
        return self._request_json("GET", f"/jobs/{encoded_id}")

    def _tool_search_artifacts(self, args: dict[str, Any]) -> Any:
        params: dict[str, Any] = {}
        for key in (
            "job_id",
            "media_type",
            "started_after",
            "started_before",
            "q",
            "limit",
            "offset",
        ):
            val = args.get(key)
            if val is not None and val != "":
                params[key] = val
        return self._request_json("GET", "/artifacts", params=params)

    def _tool_remove_background(self, args: dict[str, Any]) -> Any:
        job_id = args.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("'job_id' must be a non-empty string.")
        raw_filename = args.get("filename", "output.png")
        if not isinstance(raw_filename, str) or not raw_filename.strip():
            raise ValueError("'filename' must be a non-empty string.")
        model = args.get("model", "ben2")
        if model not in ("ben2", "birefnet"):
            raise ValueError("'model' must be 'ben2' or 'birefnet'.")
        encoded_id = quote(job_id.strip(), safe="")
        encoded_file = quote(raw_filename.strip(), safe="")
        return self._request_json(
            "POST",
            f"/jobs/{encoded_id}/artifacts/{encoded_file}/remove-background",
            json_body={"model": model},
        )

    def _tool_models(self) -> Any:
        return self._request_json("GET", "/system/models")

    def _tool_upscale_artifact(self, args: dict[str, Any]) -> Any:
        job_id = args.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("'job_id' must be a non-empty string.")
        raw_filename = args.get("filename", "output.png")
        if not isinstance(raw_filename, str) or not raw_filename.strip():
            raise ValueError("'filename' must be a non-empty string.")
        encoded_id = quote(job_id.strip(), safe="")
        encoded_file = quote(raw_filename.strip(), safe="")
        return self._request_json(
            "POST",
            f"/jobs/{encoded_id}/artifacts/{encoded_file}/upscale",
            json_body={
                "engine": args.get("engine", "seedvr2_3b"),
                "color_fix": args.get("color_fix", "lab"),
            },
        )

    def _tool_interpolate_video(self, args: dict[str, Any]) -> Any:
        job_id = args.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("'job_id' must be a non-empty string.")
        raw_filename = args.get("filename", "output.mp4")
        if not isinstance(raw_filename, str) or not raw_filename.strip():
            raise ValueError("'filename' must be a non-empty string.")
        encoded_id = quote(job_id.strip(), safe="")
        encoded_file = quote(raw_filename.strip(), safe="")
        return self._request_json(
            "POST",
            f"/jobs/{encoded_id}/artifacts/{encoded_file}/interpolate",
            json_body={"factor": 2},
        )

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "h3_status":
                data: Any = self._tool_status()
            elif name == "h3_models":
                data = self._tool_models()
            elif name == "h3_generate_image":
                data = self._tool_generate_image(arguments)
            elif name == "h3_generate_video":
                data = self._tool_generate_video(arguments)
            elif name == "h3_get_job":
                data = self._tool_get_job(arguments)
            elif name == "h3_search_artifacts":
                data = self._tool_search_artifacts(arguments)
            elif name == "h3_remove_background":
                data = self._tool_remove_background(arguments)
            elif name == "h3_upscale_artifact":
                data = self._tool_upscale_artifact(arguments)
            elif name == "h3_interpolate_video":
                data = self._tool_interpolate_video(arguments)
            else:
                return _tool_text_result(f"Unknown tool: {name}", is_error=True)
        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
            return _tool_text_result(f"Tool '{name}' failed: {exc}", is_error=True)
        return _tool_text_result(data, is_error=False)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one parsed JSON-RPC 2.0 request/notification; return response or None."""
        if not isinstance(message, dict):
            return _jsonrpc_error(
                None, _JSONRPC_INVALID_REQUEST, "Invalid Request: expected object"
            )

        req_id = message.get("id")
        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(
                req_id, _JSONRPC_INVALID_REQUEST, "Invalid Request: missing method"
            )

        # Notifications carry no id (or explicitly start with notifications/) -> never respond.
        is_notification = "id" not in message or method.startswith("notifications/")
        if method == "notifications/initialized" or (is_notification and "id" not in message):
            return None

        params = message.get("params")
        if params is not None and not isinstance(params, dict):
            return _jsonrpc_error(
                req_id, _JSONRPC_INVALID_PARAMS, "Invalid params: expected object"
            )
        params_dict: dict[str, Any] = params or {}

        if method == "initialize":
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": _server_version(),
                    },
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": MCP_TOOLS})

        if method == "tools/call":
            tool_name = params_dict.get("name")
            if not isinstance(tool_name, str) or tool_name not in _TOOL_NAMES:
                return _jsonrpc_error(
                    req_id,
                    _JSONRPC_INVALID_PARAMS,
                    f"Unknown tool: {tool_name!r}",
                )
            raw_args = params_dict.get("arguments")
            if raw_args is None:
                arguments: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                arguments = raw_args
            else:
                return _jsonrpc_error(
                    req_id,
                    _JSONRPC_INVALID_PARAMS,
                    "Tool 'arguments' must be a JSON object.",
                )
            return _jsonrpc_result(req_id, self._dispatch_tool(tool_name, arguments))

        return _jsonrpc_error(req_id, _JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}")

    def handle_json_line(self, line: str) -> str | None:
        """Parse and handle a single newline-delimited JSON-RPC line."""
        stripped = line.lstrip("\ufeff").strip()
        if not stripped:
            return None
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            err = _jsonrpc_error(None, _JSONRPC_PARSE_ERROR, f"Parse error: {exc}")
            return json.dumps(err, ensure_ascii=False)
        try:
            response = self.handle_message(payload)
        except Exception as exc:
            req_id = payload.get("id") if isinstance(payload, dict) else None
            err = _jsonrpc_error(req_id, _JSONRPC_INTERNAL_ERROR, f"Internal error: {exc}")
            return json.dumps(err, ensure_ascii=False)
        if response is None:
            return None
        return json.dumps(response, ensure_ascii=False)

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Serve JSON-RPC 2.0 MCP messages line-by-line over stdio until EOF."""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        for line in in_stream:
            reply = self.handle_json_line(line)
            if reply is not None:
                out_stream.write(reply + "\n")
                out_stream.flush()


def main() -> None:
    """CLI entrypoint for `h3-combo-mcp` and `python -m h3_combo.mcp_server`."""
    with H3ComboMcpServer() as server:
        server.serve_stdio()


if __name__ == "__main__":
    main()
