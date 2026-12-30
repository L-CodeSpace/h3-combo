# H3-Combo (v0.2.0 Pure Tela)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/L-CodeSpace/h3-combo/blob/main/colab/H3_Combo_Colab.ipynb)

面向 **Google Colab CUDA 环境** 的 **零 PyTorch / 零 Diffusers 纯 Tela 原生引擎视频与图像创作套件**（FastAPI + OpenAPI + 单文件 Vite/React 创作台，普通创作免登录，服务管理需管理员密钥）。

## v0.2.0 核心特性

- **彻底剥离 PyTorch / Diffusers / Qwen / Wan / HyperFlow 历史包袱**：
  - 核心推理完全运行在原生 C++/CUDA 库 **[Tela 0.6.1](https://github.com/sfumato-ai/tela/releases/tag/v0.6.1)**（`libtela.so` + SM 8.9 `libtela-slerp.so`）之上，Python 端零 `torch` / `diffusers` / `transformers` / `peft` 依赖，秒级同步环境与极低常驻内存。
  - 单卡工作台直接由空闲自动回收的 Tela 独立子进程承载（默认空闲 600s 释放，支持 `POST /system/tela/release` 一键释放）。
- **Tela 视频创作（默认 π-H3 1.5 双模式 + AnyFlow 2.0）**：
  - **高质量（默认）**：`π-H3 1.5` 4 步（`piflow4`）+ `Video VAE FP16`（`PI_VAE[4]` LoRA），画质与运动稳定性最佳。
  - **均衡**：`π-H3 1.5` 4 步（`piflow4`）+ `DWD 直出`，省去视频 VAE 解码时间。
  - **极速**：`π-H3 1.5` 2 步（`piflow2`）+ `Spark 全程稀疏 + Spectral` + `DWD 直出`，并支持可选 **RelayVSR ×2**（640×384 生成后原生 2× 超分至 1280×768）。
  - **AnyFlow 2.0**：`anyflow4` + `Video VAE FP16`，可与 π-H3 1.5 自由对比。
  - **完整右侧参数面板**：自由比例快捷按钮（16:9 / 9:16 / 1:1 / 21:9）、预设尺寸下拉、W↔H 互换、32px 步长自由宽高滑块、视频时长（3～15 秒）、同步立体声开关、批量条数（1～4 条）、自定义步数与 `TelaNoise` 随机程度（主种子 / 变化种子 / SLERP 混合）。
- **Tela 生图创作（Ideogram 4.6 dev + H3-Image）**：
  - **Ideogram 4.6 dev（9.3B INT8-ConvRot + FLUX.2 VAE）**：支持 1K/2K 高质量文生图与精准文字排版，支持上传 **1～4 张参考图**进行多图融合/局部编辑（通过原生 `tela_picture` C ABI 传入）、`--snapback` 背景一致性锁定、`match_ref_size` 自动跟随主参考图尺寸以及自定义步数（默认 12 步，范围 4～30）。
    - > 注意：`Ideogram/ideogram-4.6-dev` 为 HuggingFace 门控仓库，首次下载前需在页面同意许可并配置 `HF_TOKEN`。
  - **H3-Image（Pruned INT8 + H3-Image FP16 / Ostris VAE）**：原生支持最高 4K（3552×4736 总像素内），提供高质量（≥4MP 超采降噪）/ 均衡 / 极速（Spectral + 大图 Spark）三档，完整支持 `0%～100%` SLERP 随机度与 1～10 张连抽。
- **全局外接多模态提示词润色**：
  - 支持任意 OpenAI 兼容多模态 LLM（Gemini / GPT-4o / 中转站），内置 H3 视频、H3 生图与 `Ideogram 4.6` 专用 Markdown Prompt Skills，自动注入当前分辨率、时长、音效与参考图。
- **组合测试（Benchmark Lab）**：
  - 纯 Tela 配方横向对比：`tela-pih3`（π-H3 1.5 双模式 + AnyFlow）、`tela-720p`、`tela-dwd`、`tela-image`（H3-Image vs Ideogram 4.6）、`tela-480p`、`tela-all` 及自定义多组测试，自动输出 `report.json`、`summary.csv` 与 `benchmark.zip`。

## Google Colab CUDA 一键部署

打开 [Colab Notebook](colab/H3_Combo_Colab.ipynb)，连接 GPU 运行时（推荐 L4 / A100 / H100）。Notebook 通过 HTTPS 下载 [GitHub main 源码压缩包](https://codeload.github.com/L-CodeSpace/h3-combo/tar.gz/refs/heads/main)，校验 PAX 提交号后按 `uv.lock` 同步依赖。

| 单元 | 操作 |
| --- | --- |
| Cell 1 | 选择本地磁盘或 Google Drive，设置模型缓存、输出目录和可选的 `HF_TOKEN`（使用 Ideogram 4.6 需配置）。 |
| Cell 2 | 下载最新 `main.tar.gz` 到独立 `/content/h3-source-*` 目录，同步轻量 `colab` 依赖并预检 Tela 运行时配置。 |
| Cell 3 | 启动独立监管进程与推理服务（日志位于 `/content/h3_combo_server.log`）。 |
| Cell 4 | 按需开启 Cloudflare、Gradio、Colab 内置代理或 ngrok 公网入口。 |
| Cell 5 | 一键运行纯 Tela 对比基准（如 `tela-pih3` / `tela-image`）并自动预览与下载 ZIP。 |

### Colab Secret 自动读取

在 Colab 左侧密钥面板添加以下 Secret 并授权当前笔记本（表单手填优先，留空自动读取）：

| Secret 名称 | 对应配置 | 生效位置 |
| --- | --- | --- |
| `HF_TOKEN` | `HF_TOKEN` | Cell 1，Hugging Face 门控权重下载（如 Ideogram 4.6） |
| `BASE_URL` | `PROMPT_LLM_BASE_URL` | Cell 3，提示词润色服务地址 |
| `API_KEY` | `PROMPT_LLM_API_KEY` | Cell 3，提示词润色服务密钥 |
| `MODEL` | `PROMPT_LLM_MODEL` | Cell 3，提示词润色模型 |
| `ADMIN_SECRET` | `ADMIN_SECRET` | Cell 3，管理员全员产物视角与服务热更新 API |

## 核心接口概览

| 接口 | 说明 |
| --- | --- |
| `POST /jobs/video/tela` | 提交 Tela 视频生成（返回任务数组 `list[JobProgressSnapshot]`），支持自由 `width`/`height`、`duration_sec`、`generate_audio`、`steps`、`count`、`variation_strength` 与 `recipe`。 |
| `POST /jobs/image/tela` | 提交 Tela 生图 / Ideogram 4.6 编辑（返回任务数组），支持 `reference_asset_ids`（1～4 张）、`match_ref_size`、`steps`、`count` 与 `recipe`。 |
| `POST /system/tela/release` | 立即释放空闲驻留的 Tela CUDA 子进程并归还显存（队列忙碌时返回 409）。 |
| `GET /benchmarks/options` | 返回视频/图片推荐档位（`quality_tela` / `balanced_tela` / `fast_tela` / `anyflow_tela` / `ideogram_default` / `image_quality` 等）与合法配方集合。 |
| `POST /jobs/benchmark` | 提交固定方案或自定义多组纯 Tela 横向对比测试。 |
| `GET /system/logs` / `GET /system/logs/download` | 分页查看或下载服务运行日志。 |
| `POST /system/update` / `restart` / `stop` / `rollback` | 需 `X-H3-Admin-Secret` 的监管进程热更新与紧急重启接口。 |

## Tela 随机程度（SLERP）说明

| 随机程度 | 实际使用的噪声 |
| --- | --- |
| `0%` | 只使用主种子 |
| `1%～99%` | 主种子与变化种子球面插值（SLERP，需 Linux x86_64 SM 8.9 显卡，如 L4；Ideogram 4.6 仅支持 `0%` 和 `100%`） |
| `100%` | 只使用变化种子 |

## 本地快速启动（Mock 仿真模式，使用 `uv`）

```bash
uv sync --locked --extra dev
H3_ENGINE_MODE=mock uv run --locked --extra dev h3-combo
```

启动后访问：
- `http://127.0.0.1:8000/`：Vite + React 单文件 HTML 创作台
- `http://127.0.0.1:8000/docs`：Swagger OpenAPI
- `http://127.0.0.1:8000/redoc`：ReDoc 文档

## 前端开发与单文件构建（使用 `pnpm`）

前端源码位于 `frontend/`，打包后自动输出单个自包含文件 `src/h3_combo/web/index.html`（Colab 与后端运行无需 Node.js）：

```bash
cd frontend
pnpm install
pnpm dev        # 本地 HMR 开发（自动代理 API 至 http://127.0.0.1:8000）
pnpm typecheck  # TypeScript 严格类型检查
pnpm build      # 编译打包单文件 src/h3_combo/web/index.html
```

## License

[MIT](LICENSE)
