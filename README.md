# H3-Combo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/L-CodeSpace/h3-combo/blob/main/colab/H3_Combo_Colab.ipynb)

面向 **Google Colab CUDA 环境** 的 **MiniMax H3 视频 + 图像全能加速推理套件**（FastAPI + OpenAPI + 单文件 Vite/React 创作台，零鉴权）。

## 核心特性

- **全模态 H3 全家桶（生成 + 编辑）**：
  - **图像生成 & 编辑**：`MiniMaxAI/MiniMax-H3-Image`（文生图原生最高 4K + 1–16 张参考图 `<Picture N>` 编辑，支持自定义 32px 步长宽高）。
  - **视频 + 原生 32kHz 立体声音频生成 & 编辑**：
    - **极速抽卡档（14B，4–8 步，CFG=1.0）**：`VideoRebirthAI/hyperflow-h3-flash`（`fl2va_int8_convrot` 文生/图生/首尾帧；`ref2va_int8_convrot` 多参考视频编辑）。
    - **旗舰电影档（33B，20–30 步）**：`MiniMaxAI/MiniMax-H3`（`fl2va` / `ref2va`）。
- **最高 60s 自动分段长视频 + 显式优先级续写队列**：
  - FL2VA 视频生成支持最高 **60s**，超过 10s 自动按 10s 切段（避免 `<2s` 碎段），峰值显存始终锁定在单段 ≤10s。
  - 在「显存模型优先 > 内存热待命」基础上支持 `HIGH > NORMAL > LOW` 显式优先级；长视频后续续写段自动提为 `HIGH` 连续跑完，首段/每段出片后立即可在线预览与单段下载，支持随时**提前中止并自动拼接已出片片段**。
- **全局外接多模态提示词润色（内置 MiniMax 官方 Prompt Skills）**：
  - 已移除笨重的本地 PE 权重，改为后端持久化的全局共享 OpenAI 兼容多模态 LLM（支持 Gemini / GPT-4o / 中转站等，API Key 仅脱敏展示）。
  - 内置 MiniMax 官方 H3 / H3-Image 场景化 Markdown Skills（覆盖 `T2VA/I2VA/FL2VA/L2VA/Ref2VA/ControlNet/Viggle/Image T2I/Image Edit`），自动注入画幅、时长、音效、模型能力与参考图缩略图，单次会话返回正向 + 负向提示词；支持在 `{cache_dir}/prompt_skills/` 热覆盖或追加 `custom_global.md`。
- **共享底座 + 三级状态池 + 硬上限资源预算**：
  - 全家桶共享同一个 32B `Qwen3-VL` 文本编码器（FP8/INT8 量化，`Pinned` 常驻 RAM）；视频/图像 VAE 分池复用，排空式安全卸载（`DRAINING`），按 `job_id` 强隔离产物。
- **前沿 CUDA 加速计算栈（零源码编译、Colab 秒装）**：
  - 通过 Hugging Face `kernels` 加载预编译 Hub 注意力核（`sage_blackwell_hub` → `sage_hub` → `flash_4_hub` / `_flash_3_hub` / `flash_hub` → SDPA），配合 `TorchAO` INT8/FP8、`mmgp` / Diffusers 异步换页与 `FirstBlockCache` / `MagCache`。

## Google Colab CUDA 一键部署

点击顶部 **Open in Colab** 徽章或打开 [colab/H3_Combo_Colab.ipynb](colab/H3_Combo_Colab.ipynb)，依次运行 Cell 1–4 即可（Cell 2 会直接从 GitHub `latest` Release 拉取预打包的 `.whl` 产物，内置单文件 HTML 创作台与全部 MiniMax 官方 Prompt Skills，**无需拉取源码或 Node.js**），通过 Cloudflare Tunnel 公网 HTTPS 打开 `/` 与 `/docs`。

> **首次实测建议**：
> 1. 在 Cell 1 填入已同意 MiniMax-H3 协议的 `HF_TOKEN`；默认使用 Colab 本地高速盘（若挂载 Google Drive 缓存请确保剩余空间 ≥ 200 GB）。
> 2. 优先从官方核心主仓模型开始测试：**极速视频 14B（Flash FL2VA）**、**电影旗舰 33B（Pro FL2VA）** 与 **H3-Image 33B**。

## 本地快速启动（Mock 仿真模式，使用 `uv`）

```bash
uv sync --extra dev
H3_ENGINE_MODE=mock uv run h3-combo
```

启动后访问：
- `http://127.0.0.1:8000/`：Vite + React 单文件 HTML 创作台（shadcn/ui Base UI + Motion、亮/暗/跟随系统主题、`@` 素材引用、本地产物缓存与复用）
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
