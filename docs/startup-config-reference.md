# H3-Combo 启动配置参数参考文档

本文档完整列出 H3-Combo 在 **Google Colab（`google-colab-cli` / Notebook）** 与 **本地环境** 下的全部启动配置参数、默认值、生效位置及安全实践。

> **安全边界**：所有真实密钥（`H3_ADMIN_SECRET`、`HF_TOKEN`、`H3_PROMPT_LLM_API_KEY`、`FRP_AUTH_TOKEN`）只写入项目根目录的 **`.env.colab.local`**（已被 `.gitignore` 严格忽略），**严禁提交 Git**；对外分享或新建环境时请从零密钥模板 [`.env.colab.example`](../.env.colab.example) 复制。

---

## 1. 快速上手（下次一键启动）

```powershell
# 1. 仅校验本机 .env.colab.local 参数是否完整（不拉起 GPU，零费用）
.\colab\launch_cli.ps1 -DryRun

# 2. 一键分配 L4、部署 H3-Combo、开启 Cloudflare 隧道、接管 FRP 302、启动两阶段权重预下载
.\colab\launch_cli.ps1

# 3. 启用前台 60s 心跳保活（空闲满 IDLE_STOP_MINUTES 自动停机释放 L4）
.\colab\launch_cli.ps1 -KeepAlive

# 4. 蓝绿切换：新机就绪后顺带关闭指定旧实例（如旧网页 L4）
.\colab\launch_cli.ps1 -StopOldEndpoint "gpu-l4-s-xxxxxxxxxxxxx"
```

---

## 2. Web Notebook ↔ 环境变量 ↔ `.env.colab.local` 对照总表

| Web Notebook 表单 / Secret | H3-Combo 服务端环境变量 | `.env.colab.local` 键名 | 说明 |
| --- | --- | --- | --- |
| Cell 1 · `HF_TOKEN` / Secret `HF_TOKEN` | `H3_HF_TOKEN` / `HF_TOKEN` | `HF_TOKEN` | HuggingFace 门控模型令牌（Ideogram 4.6 必需） |
| Cell 3 · `PORT` | `H3_PORT` | `H3_PORT` | FastAPI 服务监听端口（默认 `8000`） |
| Cell 3 · `ENGINE_MODE` | `H3_ENGINE_MODE` | `H3_ENGINE_MODE` | `cuda` / `auto` / `mock` |
| Cell 3 · `TELA_IDLE_S` | `H3_TELA_IDLE_S` | `H3_TELA_IDLE_S` | Tela 空闲自动热停泊/释放显存秒数（默认 `600`） |
| Cell 3 · `OUTPUT_TTL_HOURS` | `H3_OUTPUT_TTL_HOURS` | `H3_OUTPUT_TTL_HOURS` | 产物按小时自动清理 TTL（默认 `24`，`0` 禁用） |
| Cell 3 · `OUTPUT_MAX_GB` | `H3_OUTPUT_MAX_GB` | `H3_OUTPUT_MAX_GB` | 产物目录最大磁盘配额 GB（默认 `20`，`0` 不限） |
| Cell 3 · `ADMIN_SECRET` / Secret `ADMIN_SECRET` | `H3_ADMIN_SECRET` | `H3_ADMIN_SECRET` | 管理员全员视角 + `/system/update` 热更新密钥 |
| Cell 3 · `PROMPT_LLM_BASE_URL` / Secret `BASE_URL` | `H3_PROMPT_LLM_BASE_URL` | `H3_PROMPT_LLM_BASE_URL` | 外接 OpenAI 兼容多模态润色服务地址 |
| Cell 3 · `PROMPT_LLM_API_KEY` / Secret `API_KEY` | `H3_PROMPT_LLM_API_KEY` | `H3_PROMPT_LLM_API_KEY` | 外接润色服务 API Key |
| Cell 3 · `PROMPT_LLM_MODEL` / Secret `MODEL` | `H3_PROMPT_LLM_MODEL` | `H3_PROMPT_LLM_MODEL` | 外接润色模型 ID |
| Cell 4 · `TUNNEL_PROVIDER` | —（`colab/cli_deploy.py` 消费） | `TUNNEL_PROVIDER` | 公网隧道：`cloudflare` / `gradio` |
| FRP Cell · `SERVER_ADDR` 等 | —（`colab/cli_deploy.py` 消费） | `FRP_*` | 固定入口 FRP 客户端与本地 302 转发配置 |
| 网页「权重预下载」弹窗 | —（`colab/cli_deploy.py` 调 API） | `PREFETCH_STAGE1_BUNDLES` / `STAGE2` | 启动后自动后台两阶段预下载权重 |

---

## 3. 全量参数详解

### 3.1 `google-colab-cli` 会话与保活控制（仅本机 / 部署脚本消费）

| 参数名 | 默认值 | 必填 | 说明 |
| --- | --- | :---: | --- |
| `COLAB_SESSION_NAME` | `h3-l4` | 否 | CLI 管理的命名会话名；后续可用 `colab ssh -s h3-l4 -- pwd` 直接远程执行命令 |
| `COLAB_GPU` | `L4` | 否 | 分配的 GPU 型号，支持 `T4` / `L4` / `G4` / `A100` / `H100` |
| `COLAB_CLI_REQUEST_TIMEOUT` | `300` | 否 | `colab new` / API 请求超时秒数（调大可避免高峰期开卡 `ReadTimeout`） |
| `KEEP_ALIVE_HEARTBEAT` | `0` | 否 | `1` 时脚本留在前台每 60s 打印心跳维持内核活跃；`0` 时部署完立刻返回终端 |
| `IDLE_STOP_MINUTES` | `45` | 否 | 仅 `KEEP_ALIVE_HEARTBEAT=1` 生效：队列连续空闲满 N 分钟后自动停服务退出（`0` 禁用） |
| `GITHUB_REPO` | `L-CodeSpace/h3-combo` | 否 | 部署拉取 `main.tar.gz` 源码包的 GitHub 仓库（`owner/repo`） |

### 3.2 H3-Combo 基础服务、存储与清理（`src/h3_combo/config.py`）

| 环境变量 | 默认值 | 生效范围 | 说明 |
| --- | --- | --- | --- |
| `H3_ENGINE_MODE` | `auto`（Colab 设 `cuda`） | 服务端 | 推理后端：`cuda` 强制真实 GPU、`auto` 有卡则 CUDA 否则 mock、`mock` 无卡仿真 |
| `H3_HOST` | `0.0.0.0` | 服务端 | FastAPI 绑定地址 |
| `H3_PORT` | `8000` | 服务端 | FastAPI 监听端口（隧道与网关共用此端口） |
| `H3_CACHE_DIR` | `./cache`（Colab `/content/h3_combo_cache`） | 服务端 | 模型缓存、运行日志、`timing_ema.json` 与持久化润色配置根目录 |
| `H3_OUTPUT_DIR` | `./outputs`（Colab `/content/h3_outputs`） | 服务端 | 按 `job_id` 隔离的产物与参考素材归档目录 |
| `H3_UPLOAD_DIR` | `./uploads`（Colab `/content/h3_uploads`） | 服务端 | 用户上传参考图/视频/音频的临时目录 |
| `H3_TELA_IDLE_S` | `600` | 服务端 | GPU 空闲后触发热停泊（第一周期）与彻底释放（第二周期）的秒数，最小建议 `60` |
| `H3_OUTPUT_TTL_HOURS` | `0`（Colab 设 `24`） | 服务端 | 超过 N 小时的历史产物自动清理（`0` 表示不按时间清理） |
| `H3_OUTPUT_MAX_GB` | `0`（Colab 设 `20`） | 服务端 | 产物目录配额上限（GB），超限时按最老任务淘汰，防止写满 Colab 磁盘 |
| `H3_CORS_ALLOW_ORIGINS` | `*` | 服务端 | CORS 允许源（逗号分隔或 JSON 数组），默认全开放 |
| `H3_LOG_FILE` | `<cache_dir>/logs/h3_combo.log` | 服务端 | 可选自定义日志落盘路径 |
| `H3_PROMPT_LLM_CONFIG_PATH` | `<cache_dir>/prompt_llm_config.json` | 服务端 | 可选自定义外接润色配置的落盘 JSON 路径 |
| `H3_MOCK_STEP_DELAY_S` / `H3_MOCK_VRAM_GB` / `H3_MOCK_RAM_GB` | `0.05` / `24` / `53` | 仅 Mock | 本地无卡调试仿真参数 |

### 3.3 鉴权、Hugging Face 下载与离线控制

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `H3_ADMIN_SECRET` | 空（禁用） | 管理员密钥：启用浏览器全员产物视角（`localStorage.setItem('h3_combo_admin_secret', '...')`）与 `/system/update` / `/system/restart` / `/system/rollback` 热更新 API |
| `HF_TOKEN` / `H3_HF_TOKEN` | 空 | Hugging Face 访问令牌（解析优先级：`H3_HF_TOKEN` > `HF_TOKEN` > `HUGGING_FACE_HUB_TOKEN`），下载门控仓库 `Ideogram/ideogram-4.6-dev` 必需 |
| `HF_HUB_ENABLE_HF_TRANSFER` | `1` | 启用 Rust 多线程高速拉取 Hugging Face 大权重文件 |
| `HF_HUB_DISABLE_XET` | `1` | 禁用易卡死的 `hf-xet` 通道，走稳定可断点续传的 HTTP 下载 |
| `TELA_OFFLINE` | 未设置 | 设为 `1` 时强制 Tela 离线仅读本地缓存，禁止运行时联网回源 |

### 3.4 外接多模态提示词润色模型

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `H3_PROMPT_LLM_BASE_URL` | 空 | OpenAI 兼容 API Base URL（如 `https://your-proxy.example.com/v1`） |
| `H3_PROMPT_LLM_API_KEY` | 空 | 对应 API Key（服务端保存，前端接口仅脱敏回显） |
| `H3_PROMPT_LLM_MODEL` | 空 | 目标多模态模型 ID（如 `gpt-6-luna` / `gemini-2.5-flash`） |

> 优先级说明：若 `<cache_dir>/prompt_llm_config.json` 已存在（曾在网页右上角保存过配置），服务优先读取已保存配置；全新开机空盘时自动采用上述环境变量初始化。

### 3.5 两阶段权重后台预下载（`PREFETCH_STAGE1_BUNDLES` / `PREFETCH_STAGE2_BUNDLES`）

启动脚本在 H3-Combo 就绪后，会拉起独立后台进程 `/content/h3_prefetch_worker.py`（日志见 `/content/h3_prefetch_worker.log`），通过本地 `POST /system/weights/prefetch` **严格按顺序分两阶段下载**（不阻塞网页访问与出图，共享 32B 文本编码器与 VAE 自动去重）：

- `PREFETCH_STAGE1_BUNDLES`：第一阶段优先拉取的主力权重包（逗号分隔），推荐 **`h3_image,pih3_vae`**（让主力生图与主力视频最快可用）。
- `PREFETCH_STAGE2_BUNDLES`：第二阶段在主力包就绪后自动补齐的权重包；填 **`ALL`** 自动补齐其余全部可用包（门控包在未配 `HF_TOKEN` 时自动跳过），也可手写逗号列表，留空表示只拉阶段 1。

全部 16 组可选 `bundle_id` 清单（与 `src/h3_combo/tela_assets.py` 同步）：

| `bundle_id` | 类别 | 门控 (`HF_TOKEN`) | 说明 |
| --- | :---: | :---: | --- |
| `h3_image` | 图像 | 否 | **主力生图**：MiniMax H3-Image INT8 + 共享 32B W4A8 编码器 + H3 FP16 VAE |
| `h3_image_int4` | 图像 | 否 | MiniMax H3-Image INT4 轻量秒切（10.97 GiB，53 GB 内存支持三模型同驻热停泊） |
| `pih3_vae` | 视频 | 否 | **主力视频**：π-H3 1.5 INT8 + 4 步适配器 + Video/Audio VAE（与 `h3_image` 共享 32B 编码器） |
| `pih3_int4` | 视频 | 否 | AnyFlow 2.0 INT4 轻量主干（10.97 GiB，冷载快 ~2×、支持三模型热停泊秒切） |
| `pih3_dwd` | 视频 | 否 | π-H3 1.5 DWD 免解码 2 步极速 / 4 步均衡适配器 |
| `ref2va` | 视频 | 否 | Ref2VA INT8 多图/视频/音频参考生视频（AnyFlow 2.0 4 步 + Pika Flex 6 步） |
| `ref2va_int4` | 视频 | 否 | Ref2VA W4A8 Singularity INT4 轻量版（10.96 GiB，体积直降 44%） |
| `ref2va_singularity_v3` | 视频 | 否 | Singularity V3 电影动感 Ref2VA INT8（19.53 GiB） |
| `viggle_remake_int4` | 视频 | 否 | Viggle Remake INT4 角色换人/编辑双主干（Swap + Edit，6 步 W4A8） |
| `ideogram_46` | 图像 | **是** | Ideogram 4.6 dev 排版与 1–4 图参考编辑（需提前同意 HF 协议并配置 `HF_TOKEN`） |
| `upscaler_seedvr2_3b` | 视频 | 否 | SeedVR2 3B INT8 ×2 独立图/视频超分（3.69 GiB） |
| `upscaler_seedvr2_7b` | 视频 | 否 | SeedVR2 7B Sharp INT8 ×2 旗舰图/视频超分（8.23 GiB） |
| `upscaler_relayvsr_x4` | 视频 | 否 | RelayVSR ×4 极速 4 倍图/视频超分（4.93 GiB） |
| `matting_ben2` | 图像 | 否 | BEN2 极速透明 PNG 抠图（ONNX · 213 MB） |
| `matting_birefnet` | 图像 | 否 | BiRefNet Matting 发丝精细透明抠图（ONNX · 897 MB） |
| `rife_v425` | 视频 | 否 | RIFE 4.25 Lite ONNX GPU 2× 48fps 插帧（22 MB） |

### 3.6 公网高速隧道与 FRP 302 固定入口

| 参数名 | 默认值 | 说明 |
| --- | --- | --- |
| `TUNNEL_PROVIDER` | `cloudflare` | 公网隧道：`cloudflare`（推荐，`trycloudflare.com` 高速稳定）或 `gradio` |
| `TUNNEL_JSON_PATH` | `/content/tunnel_url.json` | 保存最新随机公网链接的 JSON 文件路径，供本地 302 重定向服务动态读取 |
| `FRP_ENABLED` | `1` | `1` 自动启动独立后台 302 服务与 `frpc`；`0` 禁用 FRP |
| `FRP_SERVER_ADDR` | 空 | FRP 服务端 IP 或域名（为空时自动跳过 FRP） |
| `FRP_SERVER_PORT` | `7000` | FRP 服务端通信端口 |
| `FRP_AUTH_TOKEN` | 空 | FRP 服务端鉴权 Token |
| `FRP_PROXY_NAME` | `h3-combo-redirect` | FRP 代理名称（**同名代理同一时间只能连一台实例**，蓝绿切换时需确保旧机已停） |
| `FRP_LOCAL_IP` | `127.0.0.1` | 本地 302 重定向服务绑定 IP |
| `FRP_LOCAL_PORT` | `8001` | 本地 302 重定向服务端口（以独立后台进程运行，不随内核重启挂掉） |
| `FRP_REMOTE_PORT` | `8888` | FRP 服务端对外暴露的固定访问端口（访问 `http://<FRP_SERVER_ADDR>:<FRP_REMOTE_PORT>` 自动 302 跳转至最新公网隧道） |

### 3.7 MCP 客户端环境变量（本机连接远端服务时使用）

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `H3_COMBO_URL` | `http://127.0.0.1:8000` | `h3-combo-mcp` 连接的目标 H3-Combo 服务地址 |
| `H3_OWNER_ID` | 空 | 可选默认用户隔离标识（留空则产物公开） |
| `H3_ADMIN_SECRET` | 空 | 可选管理员密钥（与服务端一致） |

---

## 4. 启动后的常用远程运维命令

```powershell
# 查看当前所有在线 Colab 实例与计算单元实时消耗
colab sessions
colab usage

# 查看远端两阶段权重预下载实时进度（推荐配好 ~/.ssh/id_ed25519.pub 后直接用 colab ssh）
colab ssh -s h3-l4 -- tail -n 40 /content/h3_prefetch_worker.log

# 查看 H3-Combo 后端日志 / FRP 日志 / GPU 显存占用
colab ssh -s h3-l4 -- tail -n 40 /content/h3_combo_server.log
colab ssh -s h3-l4 -- tail -n 30 /content/frpc.log
colab ssh -s h3-l4 -- nvidia-smi

# 无 SSH 密钥时也可直接用内核管道执行 Shell
'!tail -n 30 /content/h3_prefetch_worker.log' | colab exec -s h3-l4

# 用完立刻停机停止计费
colab stop -s h3-l4
```
