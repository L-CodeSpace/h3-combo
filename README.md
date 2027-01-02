# H3-Combo (Pure Tela Native Engine)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/L-CodeSpace/h3-combo/blob/main/colab/H3_Combo_Colab.ipynb)

面向 **Google Colab CUDA 环境** 的 **零 PyTorch / 零 Diffusers 纯 Tela 原生引擎视频与图像创作套件**（FastAPI + OpenAPI + 单文件 Vite/React 创作台，普通创作免登录，服务管理需管理员密钥）。

- **在线 AI Agent 接入指南**：服务启动后可直接访问 `GET /llms.txt`（精简 Markdown 接入说明）、`GET /tips.md`（使用技巧与底层原理指南）、`GET /openapi.json`（完整 Schema），或运行零额外依赖标准 MCP 服务 `h3-combo-mcp`（stdio JSON-RPC 2.0）。
- **实战使用技巧与底层原因**：参见 [tips.md](src/h3_combo/server/tips.md)（与在线 `GET /tips.md` 同源，并被 `/llms.txt` 直接引用）。
- **无浏览器终端部署指南（`google-colab-cli`）**：参见 [docs/google-colab-cli.md](docs/google-colab-cli.md)（按需开卡、查看计算单元余额、类 SSH 远程命令、保活与闲置自动停机）。
- **全量启动配置参数手册**：参见 [docs/startup-config-reference.md](docs/startup-config-reference.md)（环境变量、两阶段权重预下载、Cloudflare/Gradio 隧道、FRP 302 与 `.env.colab.local` 一键启动）。
- **仓库 Coding Agent 指南**：参见 [AGENTS.md](AGENTS.md)。

## 核心特性

### 1. 纯 Tela 零 PyTorch 原生架构与亲和排队
- 核心推理完全运行在原生 C++/CUDA 库 **[Tela 0.6.4](https://github.com/sfumato-ai/tela/releases/tag/v0.6.4)**（R580+ 自动启用 `cu134` `L2::cache_hint`，含 4 槽并行 `O_DIRECT` + `PinnedUploader`、切片 Pinned DMA、H3 step-cache 与实时显存 VAE 预算；SM 8.9 请求中间 SLERP 变体时按需加载 `libtela-slerp.so`）之上，Python 端零 `torch` / `diffusers` / `transformers` / `peft` 依赖。
- **多进程显存热停泊池（3.3s–3.5s 跨模型双向秒切）与双热保活预载**：支持 1 个活跃显存进程 + 1～2 个主机内存热停泊进程（`TelaSessionPool` + `tela_free_vram`，Colab L4 实测 `H3-Image ↔ π-H3 1.5 / FL2VA` 双向热恢复 **`3.33s–3.46s`**，较冷载提速 **19～22×**、主机内存仅占 `28.4 / 53.0 GB` 零 OOM）；GPU 空闲点击「预载」走原生热停泊入池（双 20G 模型自动启用**双热保活**：原模型留 RAM 热停泊、新模型直留显存，零驱逐零 OOM）；顶部「模型待机分布与内存预载」实时展示 10 个模型槽位的显存/内存占比、一键切模与单卡 `× 卸载`（`POST /system/models/{model_id}/evict`）。
- **三层亲和排队、持久化 EMA 与实时队列抽屉**：单卡队列按 `Tier-1 显存同主干` → `Tier-1.5 内存热停泊池` → `Tier-2 mincore(2) Page Cache 热度` 120s 防饿死亲和调度，并将实测载入/推理耗时 EMA 持久化到 `timing_ema.json`；前端支持点击顶部排队/运行胶囊查看实时队列抽屉（`GET /system/queue`，隐私脱敏 + 一键取消排队），并在提交前无副作用实时预估换模与等待耗时（`POST /system/queue/estimate`）。
- **权重预下载管理**：内置 16 组按需权重包（`pih3_vae` / `pih3_int4` / `ref2va` / `ref2va_int4` / `ref2va_singularity_v3` / `viggle_remake_int4` / `pih3_dwd` / `h3_image` / `h3_image_int4` / `ideogram_46` / `upscaler_seedvr2_3b` / `upscaler_seedvr2_7b` / `upscaler_relayvsr_x4` / `matting_ben2` / `matting_birefnet` / `rife_v425`），支持状态查看与后台预拉取。

### 2. Tela 视频创作（T2V / FL2VA / Ref2VA / Viggle Remake + 独立超分 + 48fps 插帧）
- **文生视频（`t2v`）**：支持 **π-H3 1.5** 4 步（`Video VAE FP16` / `DWD 直出`）、2 步极速（`Spark 全程稀疏 + Spectral`）与 **AnyFlow 2.0（INT8 / 10.97 GiB W4A8 轻量）**；自由宽高滑块（32px 对齐）、3～15 秒、24fps、同步 32kHz 立体声与 `TelaNoise` SLERP 随机度。
- **首尾帧图生视频（`fl2va`）**：支持首帧/尾帧输入与「首尾同图（无缝循环）」。
- **多图 / 视频 / 音频参考生视频（`ref2va`）**：
  - 最高支持 **8 张参考图（`<Picture 1..8>`）+ 4 段参考视频（`<Video 1..4>`）+ 4 段参考音频（`<Audio 1..4>`）** 混传；
  - 提示词框支持 `@` 联想插入、实时标签高亮与缩略图预览条；
  - 内置 **AnyFlow 2.0（4 步 INT8）**、**Singularity V3（电影动感 INT8，19.53 GiB）**、**轻量极速 Singularity INT4（`tela-ref2va-w4a8`，10.96 GiB 省 44% 体积与显存）** 与 **Pika Flex（6 步）** 档位，智能音轨策略（`auto / generate / forced / none`）。
- **角色换人 / 视频编辑（`remake` · Viggle Remake INT4）**：上传 1 段驱动源视频 + 1～4 张新角色/场景参考图，6 步 W4A8 原生推理精准迁移动作轨迹与运镜并无损保留源视频原声（支持 Swap / Edit 双权重与可选 `remake_pins` 锚点帧）。
- **独立图/视频超分 + 实时去噪草图预览 + `tela_cancel` 热取消 + ONNX GPU 48fps 插帧**：任意已完成 PNG 或 MP4 支持一键原生 Tela 独立超分（`POST /jobs/{job_id}/artifacts/{filename}/upscale`：**SeedVR2 3B/7B Sharp ×2** / **RelayVSR ×2/×4**）；创作任务每步去噪实时推送 `≤320px` 低清草图，支持步边界优雅热取消并**保留驻留显存权重**；已完成视频支持 `POST /jobs/{job_id}/artifacts/{filename}/interpolate` 一键 **RIFE 4.25 Lite ONNX GPU 2× 插帧至 48fps**（22 MB，无损保留 32kHz 立体声音轨）。

### 3. Tela 图像创作（H3-Image INT8/INT4 + Ideogram 4.6 dev + ONNX 透明抠图）
- **MiniMax H3-Image**：6 步 PDD 极速生图，支持 **INT8 原版**与 **10.97 GiB W4A8 轻量秒切**双主干，最高支持 **16.82 MP（4K）**，支持高质量（≥4MP 超采降噪）/ 均衡 / 极速（Spectral + 大图 Spark）三档与 `0%～100%` SLERP 随机度，单次最多 10 张连抽。
- **Ideogram 4.6 dev**：9.3B INT8-ConvRot + FLUX.2 VAE，精准文字排版与 **1～4 张参考图** 多图融合/局部编辑（`--snapback` 背景锁定、`match_ref_size` 自动跟随主参考图尺寸、快捷编辑模板与参考图拖拽/`←`/`→` 换序）。
  - > 注意：`Ideogram/ideogram-4.6-dev` 为 HuggingFace 门控仓库，首次下载前需在页面同意许可并配置 `HF_TOKEN`。
- **零 PyTorch 透明通道 PNG 抠图（异步重叠 + 错峰 GPU 加速）与两段式精绘**：基于 **ONNX Runtime**（Linux CUDA 自动安装 `onnxruntime-gpu` 依然零 PyTorch），支持 **BEN2**（213 MB）与 **BiRefNet**（897 MB）；批量生图开启去背景时，GPU 写完原图即释放给下一张去噪、ONNX 抠图在后台线程异步重叠完成；空闲批量抠图（`POST /jobs/batch-remove-background`）支持自动热停泊 Tela 并切至 ONNX CUDA 加速（提速 25～35×），批末立即归还显存；工作台内置 **「草图快筛 → 同 Seed 2K/4K/720p 精绘」** 两段式加速流。

### 4. Dynamic Prompts（动态提示词）与结构化提示词润色
- 图像与视频提交接口默认开启（`dynamic_prompts=true`），支持最高 **16,000 字符**模板（单条展开后校验 `1..4000` 字符）：
  - 基础选项（支持多行与空分支）：`{埃及法老|黄金巨龙|幸运女神}`、`{|发光}`
  - 权重抽签：`{3::黄金盔甲|1::丝绒礼服}`、`{0.5::雨夜|2::晴空}`
  - 固定/范围多选与自定义分隔符：`{2$$A|B|C}`、`{1-3$$A|B|C|D}`、`{2$$、$$金光|符文|星辰}`
  - 任意深度嵌套与转义：`{华丽{黄金|银色}盔甲|长袍}`、`\{` `\}` `\|` `\\`
- 批量生成（图片 1～10 / 视频 1～4 / 批量 FL2VA 1～10）逐条独立展开，支持 `random`（批内去重）与 `combinatorial`（惰性顺序组合）；前端自动展示变量组数、组合空间与高亮抽签预览；点「**同款**」回填展开后提示词，点「**再拍**」回填原动态模板继续抽卡。
- **无硬编码 Skills 的结构化提示词润色（`POST /prompts/enhance`）**：直接向外部 LLM 透传目标模型、模式、分辨率、步数、音频/抠图与参考图等结构化调用参数，原生输出适配模型的高质量提示词。

### 5. 作品库体验、批量操作、双图对比、最近参考图缓存与 MCP
- **批量操作与双图卷帘对比**：作品库批量工具栏支持一键 **批量转视频 (FL2VA 循环动效)**（`POST /jobs/batch-fl2va`，零上传 + 自适应原图比例 + 0s 同主干亲和连跑）、**双图卷帘对比**（任意 2 张图或灯箱内原图/透明图左右拖拽对比 + 4 档底色切换）、**打包下载 ZIP**（`POST /jobs/batch-zip`，`ZIP_STORED` 零重压）、**批量抠图 (BEN2 / BiRefNet)** 与批量删除。
- **快捷「最近参考图」本地缓存**：基于浏览器 IndexedDB 自动缓存最近在 Ideogram 4.6 / FL2VA / Ref2VA 中选过的参考图（LRU 16 张），跨模式一键秒填（FL2VA 支持一键首尾同图循环）。
- **零额外依赖 MCP Server（`h3-combo-mcp`）**：仅用 Python 标准库 + `httpx` 实现 stdio JSON-RPC 2.0 MCP 服务（`H3_COMBO_URL` / `H3_OWNER_ID` / `H3_ADMIN_SECRET`），开箱提供 `h3_status`、`h3_generate_image`、`h3_generate_video`、`h3_get_job`、`h3_search_artifacts`、`h3_remove_background` 6 个工具。
- **参考素材自包含归档**：自动硬链接归档首尾帧与全部参考图/视频/音频，卡片内展示缩略图条并支持灯箱放大/试听，点「同款 / 再拍」零上传自动回填参考素材。
- **浏览器持久化视频缓存**：基于 Cache Storage（`h3-combo-media-v1`）与不可变缓存头，跨筛选与整页刷新秒开播放。
- **Unix 生成时间戳与多条件检索**：`GET /artifacts` 与 `GET /jobs` 支持按 `job_id`、开始时间范围（Unix 秒/毫秒或 ISO-8601）、媒体类型（`image`/`video`）与关键词组合筛选；前端按本地时区国际化渲染。
- **公开与多用户隔离**：不传 `X-H3-User-Id` 的任务直接公开（所有访客可见/可删）；传入后按用户隔离；配置 `ADMIN_SECRET` 可开启管理员全员视角与真删除。

## Google Colab CUDA 一键部署

> **无浏览器终端部署**：如需通过命令行按需开卡、查看计算单元余额、自动保活与闲置释放停机，请直接查看 [`google-colab-cli` 运维部署指南](docs/google-colab-cli.md)。

打开 [Colab Notebook](colab/H3_Combo_Colab.ipynb)，连接 GPU 运行时（推荐 L4 / A100 / H100）。Notebook 通过 HTTPS 下载 [GitHub main 源码压缩包](https://codeload.github.com/L-CodeSpace/h3-combo/tar.gz/refs/heads/main)，校验 PAX 提交号后按 `uv.lock` 同步依赖。

| 单元 | 操作 |
| --- | --- |
| Cell 1 | 选择本地磁盘或 Google Drive，设置模型缓存、输出目录和可选的 `HF_TOKEN`（使用 Ideogram 4.6 需配置）。 |
| Cell 2 | 下载最新 `main.tar.gz` 到独立 `/content/h3-source-*` 目录，同步轻量 `colab` 依赖并预检 Tela 运行时配置。 |
| Cell 3 | 启动独立监管进程与推理服务（日志位于 `/content/h3_combo_server.log`）。 |
| Cell 4 | 按需开启 Cloudflare、Gradio 或 Colab 内置代理公网入口。 |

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
| `POST /jobs/video/tela` | 提交 Tela 视频（1～4 条），覆盖 `t2v` / `fl2va` / `ref2va`（8图/4视频/4音频）与 `remake`（Viggle 角色换人/编辑）。 |
| `POST /jobs/{job_id}/artifacts/{filename}/upscale` | 对任意已完成图片或视频执行原生 Tela 独立超分（`seedvr2_3b` / `seedvr2_7b` / `relayvsr_x2` / `relayvsr_x4`）。 |
| `POST /jobs/{job_id}/artifacts/{filename}/interpolate` | 对任意已完成 24fps 视频执行零 PyTorch ONNX GPU 2× 补帧至 48fps（RIFE 4.25 Lite）。 |
| `POST /jobs/{job_id}/artifacts/{filename}/remove-background` | 对任意已生成图片产物执行 ONNX 透明背景抠图（`ben2` / `birefnet`）。 |
| `POST /jobs/batch-fl2va` | 批量将 1～10 条已完成图片任务零上传提交为 FL2VA 图生视频（默认首尾同图无缝循环与原图比例对齐）。 |
| `POST /jobs/batch-zip` / `POST /jobs/batch-remove-background` | 批量将 1～50 条已完成任务产物打包为 ZIP，或对 1～20 条图片任务执行批量 ONNX 抠图。 |
| `POST /prompts/enhance` | 无硬编码 Skills 的结构化调用参数透传提示词润色（支持多模态参考图）。 |
| `GET /artifacts` / `GET /jobs` | 按 `job_id`、时间范围（Unix/ISO）、`media_type` 与关键词检索产物或任务。 |
| `GET /jobs/{job_id}/references/{filename}` | 读取任务归档的参考图/视频/音频。 |
| `POST /assets/upload` / `POST /assets/from-artifact` | 上传素材或零上传复用已有产物/归档参考素材。 |
| `GET /system/status` / `GET /system/queue` / `POST /system/queue/estimate` | 查询硬件与驻留模型、查看亲和排队视图（隐私脱敏）与提交前无副作用耗时/换模预估。 |
| `GET /system/models` / `POST /system/models/{model_id}/prewarm` / `evict` | 查看 10 模型显存/内存/硬盘待机分布、发起空闲双热保活热停泊预载、单卡释放热停泊内存。 |
| `POST /system/tela/release` | 热停泊归还显存（`mode=vram`）或彻底释放 Tela 活跃与全部热停泊子进程（`mode=full`）。 |
| `GET /system/weights` / `POST /system/weights/prefetch` | 查询 16 组权重缓存状态并发起后台预下载。 |
| `GET /benchmarks/options` | 查询合法 Tela 配方目录与预设档位。 |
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

前端源码位于 `frontend/`，打包后自动输出单个自包含文件 `src/h3_combo/web/index.html`（该构建产物已加入 `.gitignore`、不提交至源码仓库；每次发版将 `.whl` 与 `index.html` 一并附在 GitHub Release 中，Colab 启动与热更新会自动拉取 `releases/latest/download/index.html`，依然无需 Node.js）：

```bash
cd frontend
pnpm install
pnpm dev        # 本地 HMR 开发（自动代理 API 至 http://127.0.0.1:8000）
pnpm typecheck  # TypeScript 严格类型检查
pnpm build      # 编译打包单文件 src/h3_combo/web/index.html
```

## License

[MIT](LICENSE)
