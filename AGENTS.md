# AGENTS.md — H3-Combo Coding Agent Guide

Repository: https://github.com/L-CodeSpace/h3-combo/

## 1. Project Overview
H3-Combo is a **zero-PyTorch, zero-Diffusers** native C++/CUDA media generation server & single-file web workbench for Google Colab CUDA (NVIDIA L4 / A100 / H100), powered by **[Tela 0.6.3](https://github.com/sfumato-ai/tela)** (`libtela.so` `cu134`/`cu128` + on-demand SM 8.9 `libtela-slerp.so`), FastAPI + OpenAPI, and Vite + React.

Supported models & capabilities:
- **MiniMax-H3 Video (`POST /jobs/video/tela`)**: `t2v` (π-H3 1.5 / AnyFlow 2.0 INT8 & 10.97 GiB W4A8 + Spark-Full), `fl2va` (first/last frame I2V), `ref2va` (up to 8 ref images `<Picture 1..8>`, 4 ref videos `<Video 1..4>`, 4 ref audios `<Audio 1..4>`, AnyFlow 2.0 4-step / Singularity V3 INT8 / Singularity W4A8 INT4 10.96 GiB / Pika Flex 6-step / 32kHz stereo audio), `remake` (Viggle-Remake-INT4 6-step Swap/Edit), `extend` (native `--extend` seamless video+audio continuation), `dub` (native `--dub` lossless `-c:v copy` 32kHz stereo AI dubbing), localized video inpainting & FaceFix (`--canvas`/`--mask`/`--denoise`/`--facefix`), live denoising step preview (`STAGE_STEP_X0` → `preview_data_url`), graceful `tela_cancel` hot-cancel (keeps resident VRAM DiT intact), post-hoc zero-PyTorch ONNX GPU RIFE 4.25 Lite 48fps interpolation (`POST /jobs/{job_id}/artifacts/{filename}/interpolate`), and standalone native Tela upscaling (`POST /jobs/{job_id}/artifacts/{filename}/upscale`: SeedVR2 3B/7B ×2, RelayVSR ×2/×4).
- **MiniMax-H3-Image, Ideogram 4.6 dev & Isolated Diffusers (`POST /jobs/image/tela`)**: H3-Image INT8 & 10.97 GiB W4A8 (ungated, up to 16.82 MP, 6-step PDD, optional Ostris 2D VAE, SLERP variation, **1–8 `<Picture 1..8>` reference editing + `--canvas`/`--mask`/`--denoise`/`--facefix` localized inpainting**), Ideogram 4.6 dev (typography + 1–4 ref image `--snapback` + **`--canvas`/`--mask`/`--denoise`/`--facefix` inpainting**, gated), plus 2 ungated lightweight SDNQ 4-bit models executed inside an on-demand isolated PyTorch/Diffusers subprocess (`workers/diffusers_worker.py` via `src/h3_combo/pipelines/diffusers_bridge.py`, reusing Colab's system Python and isolated `<cache_dir>/diffusers_site` with `--no-deps`, keeping `src/h3_combo/` strictly zero-PyTorch): **FLUX 3 Image Klein (SDNQ 4-bit, 6.19 GiB, 16-step T2I + 1–8 ref mask-free edit)** and **Qwen-Image 2.1 Turbo (SDNQ 4-bit, 10.74 GiB, 8-step bilingual T2I + 1–8 ref mask-free edit)**. Both share an in-RAM CPU hot-park LRU pool (`~2–3s` switching between each other and lightweight Tela `W4A8` video models in 53 GiB RAM) and appear in `GET /system/models` with one-click `warm_park` / `evict`, while switching to heavy Tela `INT8` video terminates the Diffusers subprocess for 100% OS VRAM reclamation.
- **Dynamic Prompts**: zero-dependency recursive-descent parser shared symmetrically in Python (`src/h3_combo/pipelines/dynamic_prompts.py`) and TypeScript (`frontend/src/pages/Console/services/dynamicPrompts.ts`). Supports `{A|B|C}`, empty branches, weights `{3::A|1::B}`, multi-select/range/custom separator `{2$$、$$A|B|C}`, nesting, escapes, `random` (batch-deduped) & `combinatorial` (lazy Cartesian).
- **Zero-PyTorch Transparent PNG Matting & Batch Actions**: ONNX Runtime (`BEN2` 213 MB / `BiRefNet` 897 MB) with async GPU/CPU post-processing overlap during inline batch generation, automatic Tela hot-park + `CUDAExecutionProvider` burst acceleration (`onnxruntime-gpu` on Linux) for idle batch matting (`POST /jobs/batch-remove-background`), post-hoc cutout via `POST /jobs/{job_id}/artifacts/{filename}/remove-background`, zero-upload batch FL2VA loop video via `POST /jobs/batch-fl2va`, two-stage draft fast-screening → same-seed 2K/4K/720p HD refine, and zero-recompression batch download via `POST /jobs/batch-zip`.
- **Skills-Free Prompt Refinement (`POST /prompts/enhance`)**: directly forwards structured invocation parameters (`PromptCallContext`: target model, mode, resolution, steps, audio/matting flags, refs, recipe) + optional multimodal images to the LLM with no hardcoded prompt skills directory.
- **Hot-Park Pool, 3-Tier Affinity Queue & Persistent EMA**: `TelaSessionPool` (1 active VRAM worker + 1–2 `tela_free_vram` RAM standby workers, ~3.5s switching, dual-hot idle prewarm via `POST /system/models/{id}/prewarm`), 120s time-budget 3-tier affinity queue (`VRAM` → `RAM hot-park` → Linux `mincore(2)` Page Cache hotness), persistent timing EMA (`cache_dir/timing_ema.json`), live queue inspection (`GET /system/queue`), and side-effect-free pre-submit estimation (`POST /system/queue/estimate`).
- **Operational, Gallery & MCP Features**: VRAM hot-parking (`tela_free_vram` / `POST /system/tela/release`), resident model awareness (`queue.resident_model`), reference archival & zero-upload reuse (`POST /assets/from-artifact`), Unix start timestamps & filtering (`GET /artifacts`, `GET /jobs`), browser Cache Storage video caching (`mediaCache.ts`), frontend IndexedDB recent reference images cache (`recentReferences.ts`), dual-image split curtain compare (`ImageCompareModal.tsx`), lightbox alpha backdrop switcher, agent discovery (`GET /llms.txt`, `GET /tips.md`, `/openapi.json`), and zero-extra-dependency stdio MCP server (`h3-combo-mcp` / `src/h3_combo/mcp_server.py`).

## 2. Hard Invariants (NEVER Violate)
1. **Zero PyTorch / Diffusers in `src/h3_combo/`**: Never import `torch`, `diffusers`, `torchvision`, `transformers`, `peft`, or `accelerate`. Enforced by `test_zero_diffusers_or_pytorch_imports_in_src`.
2. **Package Managers**:
   - Python: **always use `uv` / `uvx`** (never `pip` or `python -m pip`).
   - Frontend: **always use `pnpm` / `pnx`** (never `npm` or `npx`).
3. **Strict API Schemas**: Request/response DTOs use Pydantic v2 with `ConfigDict(extra="forbid")` where applicable and strict mypy typing (`uv run mypy src tests`).
4. **Single-File Frontend Bundle**: `pnpm --dir frontend run build` compiles the entire React app into `src/h3_combo/web/index.html` (`vite-plugin-singlefile`). This build artifact is **gitignored** (never committed to Git). On every version release, attach both `dist/h3_combo-X.Y.Z-py3-none-any.whl` and `src/h3_combo/web/index.html` to the GitHub Release; `src/h3_combo/source_archive.py` automatically downloads `releases/latest/download/index.html` during Colab startup and hot-update (still zero Node.js on Colab). Always rebuild it locally after frontend changes before local testing or building wheels.
5. **Version Bump Checklist**: When bumping `X.Y.Z`, update all 4 files together:
   - `pyproject.toml` (`version`)
   - `src/h3_combo/server/app.py` (`FastAPI(version=...)` & startup log message)
   - `tests/test_openapi_e2e.py` (`info.version` assertion)
   - `tests/test_v020_pure_tela.py` (startup log version assertion)
   Then run `uv lock` so `uv.lock` matches `pyproject.toml`.

## 3. Repository Layout
```text
src/h3_combo/
├── config.py                  # AppSettings, hardware detection, live memory sampling
├── benchmark_recipes.py       # Validated ImageRecipe / VideoRecipe catalogs & constraints
├── tela_native.py             # ctypes C ABI bindings for libtela.so / libtela-slerp.so
├── tela_assets.py             # HuggingFace weight bundles & prefetch catalog (16 bundles)
├── tela_session.py            # Multi-worker CUDA hot-park pool (TelaSessionPool), hot-reconfigure
├── tela_benchmark.py          # Recipe execution & NativeEngine / NativeCase C ABI wrapper
├── supervisor.py / deployment.py  # Colab zero-downtime hot-update supervisor
├── mcp_server.py              # Zero-extra-dependency stdio JSON-RPC 2.0 MCP server (h3-combo-mcp)
├── pipelines/
│   ├── diffusers_bridge.py    # Stdlib-only NDJSON subprocess bridge to workers/diffusers_worker.py (zero PyTorch in src)
│   ├── dynamic_prompts.py     # Zero-dependency Dynamic Prompts parser & expander
│   ├── prompt_llm.py          # Skills-free structured PromptCallContext LLM refiner
│   ├── onnx_matting.py        # ONNX Runtime CPU/GPU BEN2 / BiRefNet RGBA cutout engine
│   ├── onnx_rife.py           # ONNX Runtime GPU/CPU RIFE 4.25 Lite 2x 48fps video interpolation
│   ├── tela_upscaler.py       # Native Tela standalone upscaler (SeedVR2 3B/7B x2, RelayVSR x2/x4)
│   └── media_io.py            # PyAV video/audio decoding, thumbnail extraction & media inspection
├── scheduler/
│   ├── queue.py               # Single-GPU 3-tier affinity queue, job lifecycle, ref archival, filters
│   ├── eta.py                 # Model-load & inference ETA estimator with persistent timing_ema.json
│   ├── prewarmer.py           # Linux mincore(2) zero-I/O Page Cache hotness probe & weight path resolver
│   ├── model_residency.py     # 10-slot VRAM/RAM/Disk residency & switch ETA catalog
│   └── history_store.py       # Disk meta.json persistence & startup recovery
├── server/
│   ├── app.py                 # FastAPI factory, OpenAPI metadata, selective GZip & CORS
│   ├── schemas.py             # All Pydantic v2 request/response DTOs
│   └── routers/
│       ├── system.py          # /, /llms.txt, /redoc, /system/*, /system/queue, /system/queue/estimate
│       ├── jobs.py            # /jobs/*, /artifacts, SSE progress, matting, deletion
│       ├── batch.py           # /jobs/batch-zip, /jobs/batch-remove-background, /jobs/batch-fl2va
│       ├── assets_prompts.py  # /assets/upload, /assets/from-artifact, prompt LLM refine
│       └── deployment.py      # /system/update, /restart, /stop, /rollback (admin)
└── web/index.html             # Gitignored single-file React bundle (built locally or fetched from Latest Release)

frontend/src/pages/Console/
├── services/                  # h3Api.ts, dynamicPrompts.ts, recentReferences.ts, mediaCache.ts, jobStorage.ts
├── hooks/                     # useJobMonitor.ts, useSystemTelemetry.ts, etc.
└── components/                # WorkbenchCard, TelaTab, TelaImageTab, IdeogramQuickTemplates,
                               # DynamicPromptBar, RecentReferencesBar, PromptMentionTextarea,
                               # QueueDrawerModal, BatchFl2vaModal, ImageCompareModal,
                               # JobsPanel, JobCard, JobCardPrimitives, ArtifactLightbox,
                               # ConsoleHeader, TelaWeightsModal
```

## 4. Common Commands

### Frontend
```bash
pnpm --dir frontend exec tsc --noEmit
pnpm --dir frontend run build
```

### Backend Quality Gate & Build
```bash
uv lock
uv run ruff format src tests
uv run ruff check src tests
uv run mypy src tests
uv run pytest -v
uv build --wheel
```

### Local Mock Server (No GPU Required)
```bash
H3_ENGINE_MODE=mock uv run --locked --extra dev h3-combo
# UI: http://127.0.0.1:8000/ | Agent guide: /llms.txt | OpenAPI: /openapi.json | /docs | /redoc
```
