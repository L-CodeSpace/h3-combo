# H3-Combo v__VERSION__ — AI Agent Guide

> Zero-PyTorch native C++/CUDA Tela image & video generation service (FastAPI + OpenAPI + stdio MCP).
> Repository: https://github.com/L-CodeSpace/h3-combo/
> Full machine-readable schema: `/openapi.json` | Swagger UI: `/docs` | ReDoc: `/redoc` | MCP Server: `h3-combo-mcp`
> **Usage Tips & Engineering Rationale (Read before batch/multi-model scheduling)**: [`GET /tips.md`](/tips.md) ([GitHub](https://github.com/L-CodeSpace/h3-combo/blob/main/src/h3_combo/server/tips.md))

## Live Runtime
- Engine: `__ENGINE__` | Device: `__DEVICE__`
- Resident Model: __RESIDENT_MODEL__
- Queue: active=__RUNNING__, queued=__QUEUED__

## Capabilities
1. **Image Generation & Editing (`POST /jobs/image/tela`, batch `count: 1..10`)**
   - `tela-image` (MiniMax H3-Image INT8, default) & `tela-image-w4a8` (MiniMax H3-Image INT4, 10.97 GiB, ungated — enables 3-model concurrent hot-park in 53 GB RAM): up to 16.82 MP (width/height multiples of 32), fixed 6 steps, optional Ostris 2D VAE (`decoder: "ostris-vae"`), **1..8 `<Picture 1..8>` reference images (`reference_asset_ids`)**, **localized inpainting / img2img / FaceFix (`canvas_asset_id`, `mask_asset_id`, `denoise`, `mask_feather`, `mask_invert`, `facefix`)**, and `variation_strength: 0..100` (default `100`; `1..99` SLERP on L4 SM89).
   - `ideogram-4.6` (Ideogram 4.6 dev, gated, requires `HF_TOKEN`): typography, 1..4 reference image editing (`reference_asset_ids`, `--snapback`, `match_ref_size`), and **localized inpainting / img2img / FaceFix (`canvas_asset_id`, `mask_asset_id`, `denoise`, `mask_feather`, `mask_invert`, `facefix`)** (`steps: 4..24`, width/height multiples of 16).
   - `flux-3-klein` (`OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit`, 6.19 GiB, ungated, default 16 steps + First-Block Cache, `512..2048` px multiples of 16): photorealistic text-to-image + 1..8 mask-free reference editing (refer to inputs as `image 1`, `image 2`, ... with explicit change + preserve clauses), live Latent2RGB step preview, and pinned-DMA RAM hot-park pool.
   - `qwen-image-2.1-turbo` (`SamuelTallet/Qwen-Image-2.1-Turbo-SDNQ-4bit-dynamic-hadamard256`, 10.74 GiB, ungated, default 8 steps, `512..2048` px multiples of **32**, 64ch RGBA VAE): **native RGBA transparent PNG output (`native_rgba: true`, preserves alpha references & skips ONNX matting)**, strong Chinese/English typography, 1..8 mask-free reference editing (multi-image prompts use `<image1>`, `<image2>`, ...; single-image edits use natural phrasing without tags), Prompt Embedding LRU cache, live Latent2RGB step preview, and pinned-DMA RAM hot-park pool.
   - `krea-2-turbo` (`OzzyGT/Krea_2_Turbo_sdnq_dynamic_4bit`, 10.18 GiB, ungated, default 8 steps `4..20`, `guidance_scale=0.0`, `512..2048` px multiples of 16): fast distilled photorealistic text-to-image (Diffusers `Krea2Pipeline`, T2I only until Tela `#223` merges native ref/inpaint), with Prompt Embedding LRU cache, DiT-only SDNQ Triton MatMul, live Latent2RGB step preview, step-boundary hot-cancel, and 2-slot LRU pinned-DMA RAM hot-park pool.
   - Optional post-hoc transparent PNG cutout (zero-PyTorch ONNX Runtime, async GPU/CPU pipeline overlap during batch generation + auto-park CUDA acceleration for idle batch matting): set `remove_background: true` and `matting_model: "ben2" | "birefnet"` (keeps original PNG + outputs `output_transparent.png`; automatically skipped if output is already natively transparent).
2. **Video Generation (`POST /jobs/video/tela`, batch `count: 1..4`; `POST /jobs/batch-fl2va`, batch 1..10 images)**
   - `mode: "t2v"`: Text-to-Video (`π-H3 1.5` 4-step/2-step, lightweight **`quality_int4_tela` (`tela-w4a8`, 10.97 GiB)**, or `AnyFlow 2.0`, 3..15s, 24fps, optional 32kHz stereo audio, and **Spark-Full** on 2/4-step samplers).
   - `mode: "fl2va"`: First/Last-Frame Image-to-Video (`first_frame_asset_id`, optional `last_frame_asset_id`; pass identical ID for seamless loop; shares the exact same `π-H3 1.5` DiT hot-park slot so switching from `H3-Image` to FL2VA takes only **`~3.5s`** once both are warm). Use `POST /jobs/batch-fl2va` to queue 1..10 completed image jobs directly from disk (zero-upload, defaults to `loop_same_frame: true`, `match_image_aspect: true`, `audio_mode: "none"`, auto-fallback to original PNG when transparent).
   - `mode: "ref2va"`: Multi-reference Video (`reference_image_asset_ids` up to 8 `<Picture 1..8>`, `reference_video_asset_ids` up to 4 `<Video 1..4>`, `reference_audio_asset_ids` up to 4 `<Audio 1..4>`, `audio_mode: "auto" | "generate" | "forced" | "none"`). Supports standard `tela-ref2va-int8`, cinematic **`tela-ref2va-singularity-v3` (Singularity V3 pruned INT8, 19.53 GiB)** (`ref2va_singularity_v3`), and lightweight **Singularity `tela-ref2va-w4a8` (INT4, 10.96 GiB, -44% disk/VRAM)** (`ref2va_fast`).
   - `mode: "remake"`: **Viggle-Remake-INT4 Character Swap / Scene Edit** (`tela-viggle-swap-w4a8` / `tela-viggle-edit-w4a8`, 6-step W4A8 10.96 GiB, exact 1 guide video `reference_video_asset_ids` + 1..4 ref images `reference_image_asset_ids`, optional `remake_pins` anchor frame numbers or `"none"`, preserves original guide video aspect/frames/audio).
   - `mode: "extend"`: **Seamless Video+Audio Continuation** (`extend_video_asset_id`, `extend_anchor: "tail" | "head"`, `extend_soft: true`, native Tela `--extend`, requires non-DWD Video VAE recipe).
   - `mode: "dub"`: **Lossless Video-to-Audio Dubbing** (`dub_video_asset_id`, native Tela `--dub` + `--audio generate`, skips Video VAE decode and remuxes original video stream via `-c:v copy` with fresh 32kHz stereo audio).
   - **Video Localized Inpainting & FaceFix**: on `t2v` / `ref2va` (non-DWD), pass `canvas_video_asset_id`, optional `mask_asset_id`, `denoise`, `mask_feather`, `mask_invert`, and `facefix: true`.
   - **Alibaba/Qwen Wan 2.2 A14B (`wan2.2-t2v-a14b` / `wan2.2-i2v-a14b`, Diffusers SDNQ 4-bit, ungated, 23.55 GiB each)**: MoE 27B dual-expert video generation via `POST /jobs/video/tela` (`mode: "t2v"` for `wan2.2-t2v-a14b`, `mode: "fl2va"` with `first_frame_asset_id` + optional `last_frame_asset_id` for `wan2.2-i2v-a14b`). Defaults to `lightx2v/Wan2.2-Lightning` 4-step (`wan-lightning4`) / 8-step (`wan-lightning8`) dual-stage LoRA (`guidance_scale=1.0`, no CFG), plus optional native non-LoRA mode (`wan-native`, 8..50 steps, `negative_prompt`, `guidance_scale`, `guidance_scale_2`). Outputs 16fps silent H.264 MP4 (480p `832×480` / 720p `1280×720`, 16px multiples, 2..6s `4k+1` frames) with live Latent2RGB first-frame preview, step-boundary hot-cancel, and exclusive VRAM/RAM lifecycle (`enable_model_cpu_offload()` + VAE tiling). Post-process Wan 2.2 MP4s directly with Tela `dub` (lossless 32kHz stereo audio), RIFE 2× (`32fps`), or SeedVR2/RelayVSR upscaling.
   - **Standalone 2D/3D Upscaling (`POST /jobs/{job_id}/artifacts/{filename}/upscale`)**: Zero-PyTorch native `tela render --upscaler` on any completed PNG or MP4 (`engine: "seedvr2_3b" | "seedvr2_7b" | "relayvsr_x2" | "relayvsr_x4"`, `color_fix: "lab" | "wavelet" | "adain" | "off"`), auto-parks idle Tela VRAM when needed and prevents double-upscaling.
   - **Live Denoising Preview & Hot-Cancel**: Creation jobs stream lightweight `≤ 320px` WebP step previews in `JobProgressSnapshot.preview_data_url` (cleared on finish, never persisted to disk). Cancelling a running job via `POST /jobs/{job_id}/cancel` invokes native `tela_cancel` at the step boundary **without killing the worker or evicting the resident DiT from VRAM**.
   - **Zero-PyTorch ONNX GPU 48fps Interpolation (`POST /jobs/{job_id}/artifacts/{filename}/interpolate`)**: Upscale any 24fps video artifact to smooth 48fps (`output_48fps.mp4`, lossless original audio preserved) using MIT-licensed RIFE 4.25 Lite ONNX (`22 MB`) with automatic Tela hot-park + CUDA burst when idle.
3. **Dynamic Prompts (Enabled by Default on Both Image & Video)**
   - Fields: `prompt` (template up to 16,000 chars; each expanded prompt must be 1..4,000 chars), `dynamic_prompts: true | false` (default `true`), `dynamic_prompt_mode: "random" | "combinatorial"` (default `"random"`).
   - Syntax:
     - Choices: `{A|B|C}` (multi-line supported, empty branch `{|glowing}` supported).
     - Weights: `{3::A|1::B}` or `{0.5::A|2::B}`.
     - Multi-select / range / custom separator: `{2$$A|B|C}`, `{1-3$$A|B|C|D}`, `{2$$、$$A|B|C}` (distinct picks, default separator `", "`).
     - Arbitrary nesting (`{golden {armor|robe}|suit}`) and escapes (`\{`, `\}`, `\|`, `\\`).
     - Single-branch `{literal}` without `|` or `$$` passes through verbatim.
   - Batch behavior: every item in `count` expands independently (`random` deduplicates within batch; `combinatorial` yields lazy Cartesian combinations). Each returned job stores the resolved prompt in `prompt_preview` and preserves the original template in `params_summary.dynamic_prompt_template`.

4. **Prompt Refinement (`POST /prompts/enhance`)**
   - Skills-free structured invocation parameter forwarding: pass `target_model`, `video_mode`, `width`, `height`, `duration_sec`, `steps`, `audio_mode`, `has_first_frame`, `has_last_frame`, `ref_video_count`, `ref_audio_count`, `remove_background`, `recipe`, plus optional multimodal reference images; returns `{"prompt", "negative_prompt", "provider", "model", "used_vision"}`.
5. **Batch Artifact Operations & Stdio MCP Server**
   - `POST /jobs/batch-fl2va`: turn 1..10 completed image jobs into FL2VA loop videos zero-upload from disk (aspect-aligned 32px resolution, Dynamic Prompts per item, same-backbone affinity queue).
   - `POST /jobs/batch-zip`: bundle 1..50 completed jobs' artifacts (excluding `thumb.webp`, optional `include_transparent_only: true`) into a zero-recompression `ZIP_STORED` archive.
   - `POST /jobs/batch-remove-background`: run sequential CPU ONNX matting (`ben2` / `birefnet`) across 1..20 completed image jobs with double-matting guard.
   - `h3-combo-mcp` (`python -m h3_combo.mcp_server`): zero-extra-dependency stdio JSON-RPC 2.0 MCP server (`protocolVersion: "2024-11-05"`, `H3_COMBO_URL` / `H3_OWNER_ID` / `H3_ADMIN_SECRET`) exposing 9 tools: `h3_status`, `h3_models`, `h3_generate_image`, `h3_generate_video`, `h3_get_job`, `h3_search_artifacts`, `h3_remove_background`, `h3_upscale_artifact`, and `h3_interpolate_video`.

## Standard Call Workflow
1. **Check status, live queue & pre-submit ETA**:
   - `GET /system/status` (check `queue.resident_model` to reuse the already-loaded model with zero reload latency).
   - `GET /system/queue` (inspect affinity-ordered running/queued jobs with privacy redaction for other users).
   - `POST /system/queue/estimate` (side-effect-free pre-submit estimation of model switching, queue wait, load/infer ETA, and missing weights).
2. **(Optional) Upload or reuse assets**:
   - Upload new file: `POST /assets/upload` (multipart `file`, returns `asset_id`).
   - Zero-upload reuse from an existing job artifact or archived reference: `POST /assets/from-artifact` (`{"job_id", "filename", "source": "artifact" | "reference", "extract_frame": "none" | "first" | "last"}`).
3. **Submit job(s)**: `POST /jobs/image/tela` or `POST /jobs/video/tela` -> returns `202 Accepted` with `list[JobProgressSnapshot]`.
4. **Track progress & queue ETA**: poll `GET /jobs/{job_id}` or subscribe to SSE `GET /jobs/{job_id}/events` until `status` is `"completed" | "failed" | "cancelled"`. The queue uses 120s time-budget 3-tier affinity scheduling (`VRAM 0s` → `Tier-1.5 RAM hot-park pool ~3.5s` → `Tier-2 Linux mincore(2) Page Cache hotness`), persistent EMA calibration (`timing_ema.json`), and streams live `queue_position`, `queue_wait_seconds`, `estimated_load_seconds`, `eta_seconds`, and `missing_weights_gib`.
5. **Download outputs, batch ZIP & cutout**:
   - Artifacts: `GET /jobs/{job_id}/artifacts/{filename}`
   - Archived inputs: `GET /jobs/{job_id}/references/{filename}`
   - Post-hoc transparent PNG cutout on any generated image: `POST /jobs/{job_id}/artifacts/{filename}/remove-background` (`{"model": "ben2" | "birefnet"}`)
   - Post-hoc 48fps video interpolation on any generated video: `POST /jobs/{job_id}/artifacts/{filename}/interpolate` (`{"factor": 2}`)
   - Post-hoc standalone image/video upscaling: `POST /jobs/{job_id}/artifacts/{filename}/upscale` (`{"engine": "seedvr2_3b" | "seedvr2_7b" | "relayvsr_x2" | "relayvsr_x4", "color_fix": "lab" | "wavelet" | "adain" | "off"}`)
   - Batch cutout (1..20 jobs): `POST /jobs/batch-remove-background` (`{"job_ids": [...], "matting_model": "ben2" | "birefnet"}`)
   - Batch ZIP download (1..50 jobs): `POST /jobs/batch-zip` (`{"job_ids": [...], "include_transparent_only": false}`)
6. **Search historical jobs & artifacts**:
   - Flat artifact search: `GET /artifacts?job_id=...&media_type=image|video&started_after=<unix_or_iso>&started_before=<unix_or_iso>&q=...`
   - Job search: `GET /jobs?job_id=...&media_type=image|video&started_after=...&started_before=...&q=...`
   - Timestamps: `started_at_ts` and `artifacts[].generated_at` are Unix epoch seconds (float).

## Headers & Visibility
- No login required for generation.
- `X-H3-User-Id`: optional user identifier. **Omit it** to create public artifacts visible to everyone; set it to isolate your jobs.
- `X-H3-Admin-Secret`: optional admin secret for cross-user listing, `GET /system/resources`, and deployment endpoints (`POST /system/update`, `/restart`, `/stop`, `/rollback`).

## Example: Batch Image Generation with Dynamic Prompts
```json
POST /jobs/image/tela
{
  "prompt": "Fantasy RPG character, {Egyptian Pharaoh|Golden Dragon|Lucky Goddess}, wearing {golden armor|velvet robe}, {black and gold|blue and gold} palette, cinematic lighting",
  "dynamic_prompts": true,
  "dynamic_prompt_mode": "random",
  "width": 768,
  "height": 1024,
  "count": 2,
  "remove_background": false
}
```

## Key Usage Tips & Why (Full Guide at `GET /tips.md`)
- **Multi-worker hot-park pool (`~3.4s` bidirectional switching & instant Image → FL2VA Video)**: `TelaSessionPool` keeps 1 active VRAM worker + 1–2 `tela_free_vram` hot-parked RAM standby workers (L4 empirical: `H3-Image ↔ π-H3 1.5/FL2VA` resumes in **`3.33s–3.46s`**, **19–22× faster** than `67–74s` cold disk load, using only `28.4 / 53.0 GB` RAM with zero OOM). Because `fl2va` shares the exact same `π-H3 1.5` DiT slot, once satisfied with an `H3-Image` output you can trigger FL2VA image-to-video in **`~3.5s`**.
- **Dual-hot idle prewarm (`POST /system/models/{id}/prewarm`)**: when GPU is idle, `warm_park` loads the target into the RAM hot-park pool; if a 20G model (e.g. `H3-Image`) is already hot and prewarming another 20G model (e.g. `pih3_vae`) would exceed the 34 GiB RAM pool budget, the pool automatically keeps the previous model hot-parked in RAM and loads the new target into VRAM (**dual-hot preservation**, zero eviction, zero OOM). Returns `409` if GPU is currently busy.
- **Batch by resident & parked models**: check `GET /system/models` and `POST /system/queue/estimate`. The queue applies 3-tier affinity (`VRAM 0s` → `Tier-1.5 RAM hot-park ~3.5s` → `Tier-2 Page Cache`).
- **True `:branch` LoRA (~6.4s) vs folded `dwd-adapter` (~72s)**: swapping `piflow4` VAE ↔ `anyflow4` VAE or `Ref2VA` AnyFlow ↔ Pika Flex takes `~6.4s`; switching `piflow2 DWD` ↔ `piflow4 DWD` or `DWD` ↔ `VAE` folds into DiT and triggers a full `~72s` reload.
- **Hot-park VRAM (`{"mode": "vram"}`) over full exit**: `tela_free_vram` frees VRAM to `0.21 GB` and resumes in **`~3.5s`**; evict a single parked slot anytime with `POST /system/models/{model_id}/evict`.
- **Right model for the job**: `H3-Image` for fast batching / 4K / SLERP / Dynamic Prompts (`canvas="native"` fast vs `"min-4mp"` high-detail small images); `Ideogram 4.6` for crisp quoted typography & 1–4 ref editing (`--snapback`); `fl2va` with `first_frame_asset_id == last_frame_asset_id` for seamless loops; `ref2va` with `<Picture 1..8>`, `<Video 1..4>`, `<Audio 1..4>`.
- **Full guide & benchmarks**: fetch `GET /tips.md` (or read `src/h3_combo/server/tips.md`).

## Operational Endpoints
- `GET /tips.md` — full Markdown usage tips, L4 benchmarks, and underlying engineering rationale.
- `GET /system/models` — list all 15 switchable models (including `flux3_klein`, `qwen_image_21_turbo`, `krea2_turbo`, `wan22_i2v_a14b`, and `wan22_t2v_a14b` Diffusers 4-bit slots) sorted by VRAM → RAM (hot-parked pool & Page Cache) → Hybrid → Disk → Not Downloaded, with `parked_pool_count`, `parked_pool_ram_gib`, `can_evict`, switch ETA, and live `prewarm` status.
- `POST /system/models/{model_id}/prewarm` & `POST /system/models/prewarm/cancel` — manually preload a cached model into the RAM hot-park pool when GPU is idle (`warm_park`, with dual-hot preservation so an existing 20G model isn't evicted; returns `409` when GPU is busy).
- `POST /system/models/{model_id}/evict` — release a single hot-parked model's host RAM & CUDA context from the standby pool.
- `GET /system/queue` — inspect live affinity-ordered running & queued tasks (with privacy redaction and `can_cancel`).
- `POST /system/queue/estimate` — side-effect-free pre-submit model switch, wait, and ETA estimate.
- `GET /benchmarks/options` — list all supported video/image presets (including `quality_int4_tela`) and valid `recipe` combinations.
- `GET /system/weights` & `POST /system/weights/prefetch` — inspect or pre-download 23 weight bundles (`pih3_vae`, `pih3_int4`, `ref2va`, `ref2va_int4`, `ref2va_singularity_v3`, `viggle_remake_int4`, `pih3_dwd`, `wan22_i2v_a14b`, `wan22_t2v_a14b`, `wan22_lightning_lora`, `h3_image`, `h3_image_int4`, `ostris_image_vae`, `flux3_klein`, `qwen_image_21_turbo`, `krea2_turbo`, `ideogram_46`, `upscaler_seedvr2_3b`, `upscaler_seedvr2_7b`, `upscaler_relayvsr_x4`, `matting_ben2`, `matting_birefnet`, `rife_v425`).
- `POST /system/tela/release` — free VRAM (`{"mode": "vram"}` hot-parks in RAM for fast resume; `{"mode": "full"}` exits worker).
- `GET /system/logs` — query runtime logs.
