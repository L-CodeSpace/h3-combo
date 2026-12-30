# H3-Combo (Pure Tela Native Engine)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/L-CodeSpace/h3-combo/blob/main/colab/H3_Combo_Colab.ipynb)

面向 **Google Colab CUDA 环境** 的 **零 PyTorch / 零 Diffusers 纯 Tela 原生引擎视频与图像创作套件**（FastAPI + OpenAPI + 单文件 Vite/React 创作台，普通创作免登录，服务管理需管理员密钥）。

- **在线 AI Agent 接入指南**：服务启动后可直接访问 `GET /llms.txt`（精简 Markdown 接入说明）与 `GET /openapi.json`（完整 Schema）。
- **仓库 Coding Agent 指南**：参见 [AGENTS.md](AGENTS.md)。

## 核心特性

### 1. 纯 Tela 零 PyTorch 原生架构
- 核心推理完全运行在原生 C++/CUDA 库 **[Tela 0.6.1](https://github.com/sfumato-ai/tela/releases/tag/v0.6.1)**（`libtela.so` + SM 8.9 `libtela-slerp.so`）之上，Python 端零 `torch` / `diffusers` / `transformers` / `peft` 依赖。
- **驻留子进程与显存热停泊**：单卡工作台支持空闲自动热停泊（`tela_free_vram` 将显存归还至 ~0.2 GB、权重保留主机内存，下次秒级恢复），支持 `POST /system/tela/release` 手动热停泊或彻底释放；顶部状态栏直接展示**当前显存驻留/热停泊模型**并支持一键切换复用。
- **权重预下载管理**：内置 7 组按需权重包（`pih3_vae` / `ref2va` / `pih3_dwd` / `h3_image` / `ideogram_46` / `matting_ben2` / `matting_birefnet`），支持状态查看与后台预拉取。

### 2. Tela 视频创作（T2V / FL2VA / Ref2VA）
- **文生视频（`t2v`）**：支持 **π-H3 1.5** 4 步（`Video VAE FP16` / `DWD 直出`）、2 步极速（`Spark + Spectral` + 可选 **RelayVSR ×2**）与 **AnyFlow 2.0**；自由宽高滑块（32px 对齐）、3～15 秒、24fps、同步 32kHz 立体声与 `TelaNoise` SLERP 随机度。
- **首尾帧图生视频（`fl2va`）**：支持首帧/尾帧输入及「首尾同图（无缝循环）」。
- **多图 / 视频 / 音频参考生视频（`ref2va`）**：
  - 最高支持 **8 张参考图（`<Picture 1..8>`）+ 4 段参考视频（`<Video 1..4>`）+ 4 段参考音频（`<Audio 1..4>`）** 混传；
  - 提示词框支持 `@` 联想插入、实时标签高亮与缩略图预览条；
  - 内置 **AnyFlow 2.0（4 步）** 与 **Pika Flex（6 步）** 双 LoRA 档位，智能音轨策略（`auto / generate / forced / none`）。

### 3. Tela 图像创作（H3-Image + Ideogram 4.6 dev + ONNX 透明抠图）
- **MiniMax H3-Image**：6 步 PDD 极速生图，最高支持 **16.82 MP（4K）**，支持高质量（≥4MP 超采降噪）/ 均衡 / 极速（Spectral + 大图 Spark）三档与 `0%～100%` SLERP 随机度，单次最多 10 张连抽。
- **Ideogram 4.6 dev**：9.3B INT8-ConvRot + FLUX.2 VAE，精准文字排版与 **1～4 张参考图** 多图融合/局部编辑（`--snapback` 背景锁定、`match_ref_size` 自动跟随主参考图尺寸）。
  - > 注意：`Ideogram/ideogram-4.6-dev` 为 HuggingFace 门控仓库，首次下载前需在页面同意许可并配置 `HF_TOKEN`。
- **零 PyTorch 透明通道 PNG 抠图**：基于 **ONNX Runtime CPU**（不抢占 Tela 显存），支持 **BEN2**（默认极速 213 MB）与 **BiRefNet**（发丝/半透明精细 897 MB）；生图面板可直接勾选「输出透明背景（RGBA PNG）」（同时保留原图），也可在历史卡片一键对已有图片抠图。

### 4. Dynamic Prompts（动态提示词）
- 图像与视频提交接口默认开启（`dynamic_prompts=true`），支持最高 **16,000 字符**模板（单条展开后校验 `1..4000` 字符）：
  - 基础选项（支持多行与空分支）：`{埃及法老|黄金巨龙|幸运女神}`、`{|发光}`
  - 权重抽签：`{3::黄金盔甲|1::丝绒礼服}`、`{0.5::雨夜|2::晴空}`
  - 固定/范围多选与自定义分隔符：`{2$$A|B|C}`、`{1-3$$A|B|C|D}`、`{2$$、$$金光|符文|星辰}`
  - 任意深度嵌套与转义：`{华丽{黄金|银色}盔甲|长袍}`、`\{` `\}` `\|` `\\`
- 批量生成（图片 1～10 / 视频 1～4）逐条独立展开，支持 `random`（批内去重）与 `combinatorial`（惰性顺序组合）；前端自动展示变量组数、组合空间、高亮抽签预览；点「**同款**」回填展开后提示词，点「**再拍**」回填原动态模板继续抽卡。

### 5. 作品库体验、参考归档与多条件检索
- **参考素材自包含归档**：自动硬链接归档首尾帧与全部参考图/视频/音频，卡片内展示缩略图条并支持灯箱放大/试听，点「同款 / 再拍」零上传自动回填参考素材。
- **浏览器持久化视频缓存**：基于 Cache Storage（`h3-combo-media-v1`）与不可变缓存头，跨筛选与整页刷新秒开播放。
- **Unix 生成时间戳与多条件检索**：`GET /artifacts` 与 `GET /jobs` 支持按 `job_id`、开始时间范围（Unix 秒/毫秒或 ISO-8601）、媒体类型（`image`/`video`）与关键词组合筛选；前端按本地时区国际化渲染。
- **公开与多用户隔离**：不传 `X-H3-Owner-Id` 的任务直接公开（所有访客可见/可删）；传入后按用户隔离；配置 `ADMIN_SECRET` 可开启管理员全员视角与真删除。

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
| `GET /llms.txt` | 面向外部 AI Agent 的 Markdown 项目速查与调用指南（含实时驻留模型与 Dynamic Prompts 语法）。 |
| `POST /jobs/image/tela` | 提交 H3-Image / Ideogram 4.6 生图（1～10 张），支持 Dynamic Prompts、多图参考与 ONNX 透明抠图。 |
| `POST /jobs/video/tela` | 提交 Tela 视频（1～4 条），覆盖 `t2v` / `fl2va` / `ref2va`（8图/4视频/4音频）与 Dynamic Prompts。 |
| `POST /jobs/{job_id}/artifacts/{filename}/remove-background` | 对任意已生成图片产物执行 ONNX CPU 透明背景抠图（`ben2` / `birefnet`）。 |
| `GET /artifacts` / `GET /jobs` | 按 `job_id`、时间范围（Unix/ISO）、`media_type` 与关键词检索产物或任务。 |
| `GET /jobs/{job_id}/references/{filename}` | 读取任务归档的参考图/视频/音频。 |
| `POST /assets/upload` / `POST /assets/from-artifact` | 上传素材或零上传复用已有产物/归档参考素材。 |
| `GET /system/status` / `POST /system/tela/release` | 查询硬件、显存驻留模型（`queue.resident_model`）并支持热停泊/彻底释放显存。 |
| `GET /system/weights` / `POST /system/weights/prefetch` | 查询 7 组权重缓存状态并发起后台预下载。 |
| `GET /benchmarks/options` / `POST /jobs/benchmark` | 查询合法 Tela 配方与提交多组横向对比测试。 |
| `POST /system/update` / `restart` / `stop` / `rollback` | 需 `X-H3-Admin-Secret` 的监管进程无中断热更新与紧急重启接口。 |

## 本地快速启动（Mock 仿真模式，使用 `uv`）

```bash
uv sync --locked --extra dev
H3_ENGINE_MODE=mock uv run --locked --extra dev h3-combo
```

启动后访问：
- `http://127.0.0.1:8000/`：Vite + React 单文件 HTML 创作台
- `http://127.0.0.1:8000/llms.txt`：AI Agent 接入指南（Markdown）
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
