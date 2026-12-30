# H3-Combo 使用技巧与底层原理指南（Tips & Why）

> 面向创作者与 AI Agent 的实战调优手册——每一条建议均基于 **Google Colab NVIDIA L4 (22.5 GiB VRAM / 53 GiB RAM)** 实机基准数据与纯 Tela C ABI 底层机制总结。
> - 仓库地址：https://github.com/L-CodeSpace/h3-combo/
> - Agent 速查入口：`/llms.txt` | 完整接口 Schema：`/openapi.json` | 本文档在线地址：`/tips.md`

---

## 一、模型切换与队列提速技巧（单次可省 65～135 秒）

### 1. 尽量顺着当前「显存驻留 / 热停泊」模型集中批量生成
- **技巧**：提交前先看页面顶部「`显存中 / 热停泊: <模型>`」胶囊（或调用 `GET /system/status` 的 `queue.resident_model`），同一批任务尽量用同主干连续生成（例如连抽 6～10 张 H3-Image），避免 `H3-Image → Ideogram 4.6 → H3-Image` 交替发送。
- **为什么（实测数据）**：
  - 同主干热复用：`load = 0.00s`，H3-Image（`768×768`）仅 **`4.2s / 张`**；
  - 跨进程切换 Ideogram 4.6：`~27～36s` 载入 + `~27s` 首次文本编码；
  - 跨主干/跨进程切换 H3-Image 或视频 DiT（`19.53 GiB`）：`~68～73s` 载入。
  - 队列默认启用 **120s 时间预算一阶亲和调度**（同主干自动合并，图片 10 连抽不会被视频任务拦腰截断；重视频插队不超过 120s 防止队首饿死），配合集中发单可将混合队列总耗时压缩 ~30%。

### 2. 视频换档区分「真 LoRA 轻切（~6.4s）」与「DWD 折叠重载（~72s）」
- **技巧**：
  - 在 `π-H3 1.5 4步 (Video VAE)` ↔ `AnyFlow 2.0 4步 (Video VAE)` 之间、或 `Ref2VA AnyFlow 4步` ↔ `Pika Flex 6步` 之间切换非常快（**~6.4s**），适合自由对比；
  - 在 `2步 DWD` ↔ `4步 DWD` 或 `DWD` ↔ `Video VAE` 之间切换开销与换主干相当（**~72s**），建议先用 `2步 DWD` 批量验构图，再统一改用 `4步 Video VAE` 出终版。
- **为什么**：
  - 标准适配器使用 Tela `:branch` 旁路 LoRA，**不修改显存里的 DiT 主干权重**，切换只需加载 0.5～2.6 GiB 旁路；
  - `dwd-adapter` 会直接**折叠写回 DiT 权重矩阵**，一旦更换 DWD 步数或切离 DWD，Tela 必须从磁盘重读整份 `19.53 GiB` 主干。

### 3. 暂时不用卡时，优先「热停泊显存」而非「彻底释放」
- **技巧**：需要归还显存但稍后还会继续生成时，调用 `POST /system/tela/release` 传 `{"mode": "vram"}`（或点击页面「释放显存」按钮）；只有在确实要腾空主机内存时才传 `{"mode": "full"}`。
- **为什么（实测数据）**：
  - `mode="vram"` 调用原生 `tela_free_vram`，约 `5.5s` 将显存从 `20.3 GB` 归零至 **`0.21 GB`**，同时将反序列化好的权重热停泊在主机内存中；下次恢复同主干仅需 **`3.58s`**（比冷启动 `~70s` 快约 **20 倍**）。
  - 系统空闲 600 秒也会自动先热停泊，再空闲一个周期才彻底退出子进程。

### 4. Colab 53 GB 内存下的最佳模型组合
- **技巧**：
  - **最从容组合**：`H3-Image + Ideogram 4.6 + BEN2/BiRefNet`（活跃主干在 22.5 GiB 显存，另一套 + 共享编码器约 `32.7 GiB` 稳留内存）；
  - **图文轻装组合**：`Ideogram 4.6 + 任意 1 套 H3 视频（π-H3 或 Ref2VA）`（约 `35～39 GiB`）；
  - **单主干视频全家桶**：`π-H3 1.5` 全模式（`T2V + FL2VA + 2/4步 DWD + 4步 VAE + AnyFlow`，共用同一 19.53 GiB 主干）；
  - **尽量避免**：短时间内在 `H3-Image (19.5 GiB)`、`π-H3 视频 (19.5 GiB)`、`Ref2VA (19.5 GiB)` 三个大主干之间高频轮换（含共享 32B 编码器 `13.7 GiB` 合计 `72.3 GiB`，超出 53 GB 物理内存，必然反复挤出 Linux Page Cache 触发冷读盘）。
- **为什么**：主机空闲内存扣除系统与推理峰值 RSS（最高 ~9 GiB）后安全缓存上限约 `38～42 GiB`；同时，后台预热器严格只在**视频纯 GPU 去噪期**且**纯空闲内存 ≥ 12 GiB** 时运行，避免与当前任务的磁盘载入争抢带宽或挤出当前文本编码器；二阶调度通过 Linux `mincore(2)` 零 I/O 探测 Page Cache 真实驻留率，仅在内存确实有显著热度差（≥50% 且高出队首 +25%）时才优先切换。

### 5. 多用户复用与持久化文本编码缓存
- **技巧**：多人共用一台服务时无需担心互相踢掉模型，也尽量复用稳定前缀提示词；提交前可先调用 `POST /system/queue/estimate`（零副作用）查看是否切模与预计耗时。
- **为什么**：同一模型家族跨用户共享常驻 CUDA 子进程与持久化 `TELA_CACHE` 文本编码缓存（命中仅需 **`0.0025s`**，免去 15～30s 文本编码）；实跑耗时通过 `cache_dir/timing_ema.json` 持久校准，重启后预估仍贴合当前显卡（L4 / A100 / H100）。

---

## 二、图像生成与透明抠图技巧（H3-Image / Ideogram 4.6 / ONNX）

### 1. H3-Image 与 Ideogram 4.6 如何分工
- **选 `MiniMax H3-Image`（默认）**：需要高吞吐抽卡（热复用 **~4.2s/张**）、最高 **16.82 MP（4K）**、SLERP 连续随机度变化（`variation_strength: 1..99`）、Dynamic Prompts 10 连抽角色立绘或概念图。
- **选 `Ideogram 4.6 dev`**：画面包含**清晰英文/数字标题文字排版**（提示词用双引号标出文字，如 `"GOLDEN GARUDA"`）、或需要上传 **1～4 张参考图** 做换背景 / 换服装 / 改文字 / 风格融合（默认开启 `--snapback` 锁定背景一致性，勾选 `match_ref_size` 自动对齐首图尺寸）。
- **为什么**：Ideogram 4.6 使用 `Qwen3-VL 8B + Flux.2 32-ch VAE + WHT256 FP8` 架构，文字保真度与参考图编辑一致性极高；H3-Image 使用 `32B W4A8 + 6 步 PDD`，单图推理快 2～3 倍且支持最高 4K 原生输出。

### 2. 分辨率选择与「防小图方格」原理
- **技巧**：
  - `H3-Image` 宽高必须为 **`32` 的倍数**；`Ideogram 4.6` 必须为 **`16` 的倍数**（长宽比 ≤ `6:1`）。
  - H3-Image 生成小图（≤ 1 MP）时：追求最高画质选「高质量」档（`canvas="min-4mp"` + `cleanup="flat"`）；批量抽卡选「均衡 / 原分辨率」（`canvas="native"`），速度可快 **3～4 倍**。
  - 小图（`< 1.1 MP`）必须使用 `Dense` 注意力，大图（≥ 2K）才开启 `Spark` 稀疏加速。
- **为什么**：H3-Image 每个视觉 token 覆盖 `32×32` 像素，过小分辨率直接去噪时 token 过少易出现块状网格；`Spark` 稀疏注意力硬件要求至少 17 个 64-token 块（`17 × 64 × 32 × 32 ≈ 1.11 MP`）。

### 3. 透明通道 PNG 抠图（BEN2 vs BiRefNet）
- **技巧**：
  - 游戏角色、道具、常规主体批量去背景用 **`ben2`**（默认，CPU 约 `9.3s`，213 MB）；
  - 复杂发丝、半透明火焰、轻纱、光晕边缘用 **`birefnet`**（CPU 约 `20.9s`，897 MB）；
  - 可在生图时直接传 `remove_background: true`（同时保留原图 `output.png` 与 `output_transparent.png`），或事后通过「批量精抠」/ `POST /jobs/batch-remove-background` 一次性处理多张；灯箱内提供 `棋盘格 / 纯黑 / 纯白 / 绿幕` 4 档底色检查边缘。
- **为什么**：抠图引擎基于零 PyTorch 的 **ONNX Runtime CPU**，**绝不抢占 Tela 驻留显存、零模型切换开销**；且后端内置二次抠图保护——对已生成透明图的任务重跑 `BiRefNet` 时，会自动从同目录原图 `output.png` 重新抠图，避免透明区域压成纯黑导致边缘失真。

---

## 三、视频生成技巧（T2V / FL2VA / Ref2VA）

### 1. 三种创作模式速选
- **`t2v`（文生视频）**：终版画质优先用 `π-H3 1.5 4步 + Video VAE FP16`；快速验证镜头/构图用 `2步 DWD`（免去 VAE 解码）；需要高分辨率可勾选 `RelayVSR ×2`（`640×384` 生成后原生 2× 超分至 `1280×768`）。
- **`fl2va`（首尾帧图生视频）**：让静态角色立绘动起来；**将首帧与尾帧设为同一张 `asset_id`** 可制作无缝循环动画（如待机呼吸、旋转金币、火焰循环）。批量对多张已生成图片做循环动效可直接调用 `POST /jobs/batch-fl2va`（零上传、自动按各图比例对齐 32px 尺寸、透明图自动回退原图、第 2 条起 0s 免换模连跑）。系统自动禁用不兼容的 DWD 并挂载完整 Video VAE。
- **`ref2va`（多图 / 视频 / 音频参考）**：最多支持 **8 张参考图（`<Picture 1..8>`）+ 4 段参考视频（`<Video 1..4>`）+ 4 段参考音频（`<Audio 1..4>`）**。在提示词里显式写明标签与对应关系（前端输入 `@` 可自动补全并高亮），例如：`<Picture 1> 中的角色沿 <Video 1> 的运镜转身，伴随 <Audio 1> 的节奏`。

### 2. 音轨策略避坑（`audio_mode`）
- **技巧**：制作无需配音的纯特效/合成素材时，请显式传 `generate_audio: false, audio_mode: "none"`；Ref2VA 单段含声参考视频希望保留原声用 `auto` 或 `forced`，希望按新场景重配音用 `generate`。
- **为什么**：`auto` 模式下单段含声参考视频会自动切换 `forced` 保留原声；而纯静音任务设 `none` 可避免模型强行生成不合时宜的环境杂音并省去音频解码时间。

### 3. 零上传跨任务接力（图 → 视频 → 抽尾帧续写 / 修图）
- **技巧**：所有历史产物及归档参考素材均支持通过 `POST /assets/from-artifact` 零上传转为 `asset_id`（支持 `extract_frame: "first" | "last"` 直接抽取视频首/尾帧），用于视频续写、Ideogram 尾帧修图或 Ref2VA 重拍。
- **为什么**：服务端同盘硬链接归档并直接登记，免去客户端反复下载/上传大文件与带宽损耗；且视频产物自带浏览器 Cache Storage 持久化缓存，刷新页面秒开不重下。

---

## 四、Dynamic Prompts 与提示词润色技巧

### 1. Dynamic Prompts 批量抽卡最佳实践
- **技巧**：
  - 基础选项 `{A|B|C}`（支持多行与空分支 `{|发光}`）、权重 `{3::黄金盔甲|1::丝绒礼服}`、多选与自定义分隔符 `{2$$、$$金币粒子|神秘符文|金色光环}`、`{1-3$$A|B|C|D}`、任意嵌套与转义（`\{` `\}` `\|` `\\`）；
  - 批量连抽推荐 `dynamic_prompt_mode: "random"`（批内最多 16 次去重重试，保证同批不撞款）；需要严格穷举少量组合时用 `"combinatorial"`（惰性笛卡尔积，百万级组合空间毫秒级按需枚举）。
- **限制与原理**：模板上限 `16,000` 字符，但**单条展开后的最终提示词须在 `1..4,000` 字符内**（超长将返回 `HTTP 422`）；历史任务 `prompt_preview` 保存实际展开文本，`params_summary.dynamic_prompt_template` 保留原模板——因此卡片点「**同款**」复现单张精确提示词，点「**再拍**」回填原始 `{...|...}` 动态模板换新种子继续抽卡。

### 2. Skills-Free 提示词润色（`POST /prompts/enhance`）
- **技巧**：调用润色接口时，尽量传齐 `target_model`、`video_mode`、`width`、`height`、`duration_sec`、`steps`、`audio_mode`、`remove_background`、`recipe` 及视觉参考图。
- **为什么**：`v0.6.0` 已彻底移除过时的静态 Prompt Skills 硬编码模板，改为直接把结构化 `[Invocation Parameters]` JSON 交给新一代多模态大模型，既降低 Token 消耗与延迟，又能让模型按自身最新认知精准适配 H3 / Ref2VA / Ideogram 4.6 特性。

---

## 五、AI Agent 与自动化调用最佳实践

1. **先探测、再排程**：批量生成前先读 `GET /system/status`（确认 `queue.resident_model`）与 `POST /system/queue/estimate`，优先安排与驻留模型一致的批次，减少换模等待。
2. **订阅 SSE 取代盲目高频轮询**：连接 `GET /jobs/{job_id}/events` 可实时收到队列位次推进（`queue_position`）、排队等待（`queue_wait_seconds`）、切模载入（`estimated_load_seconds`）、动态倒计时（`eta_seconds`）与每步去噪进度。
3. **身份头与批量拉取**：
   - 不传 `X-H3-User-Id` 生成公开产物，人工打开网页即可直接验收；多 Agent 隔离则传独立 `X-H3-User-Id`；
   - 批量下载成品优先调 `POST /jobs/batch-zip`（服务端使用 `ZIP_STORED` 零重压缩流式打包，极低 CPU 开销且自动剔除 `thumb.webp`）。
4. **原生 MCP 接入**：支持 MCP 的客户端（Claude / Cursor / Antigravity 等）可直接配置运行 `h3-combo-mcp`（环境变量 `H3_COMBO_URL`），无需手写 HTTP 胶水脚本。
