# H3-Combo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/L-CodeSpace/h3-combo/blob/main/colab/H3_Combo_Colab.ipynb)

面向 **Google Colab CUDA 环境** 的 **MiniMax H3 视频 + 图像全能加速推理套件**（FastAPI + OpenAPI + 单文件 Vite/React 创作台，普通创作免登录，服务管理需管理员密钥）。

## 核心特性

- **全模态 H3 全家桶（生成 + 编辑）**：
  - **图像生成 & 编辑**：[Tela 生图](#tela-生图) 支持 1～10 张连续出图。更多图片保留 `MiniMaxAI/MiniMax-H3-Image`（文生图原生最高 4K + 1–16 张参考图 `<Picture N>` 编辑，支持自定义 32px 步长宽高）。
  - **视频 + 原生 32kHz 立体声音频生成 & 编辑**：
    - **默认文生视频** 使用 [Tela 连续视频创作](#tela-连续视频创作)，支持选配各推理阶段。
    - **极速抽卡档（14B，4–8 步，CFG=1.0）**：`VideoRebirthAI/hyperflow-h3-flash`（`fl2va_int8_convrot` 文生/图生/首尾帧；`ref2va_int8_convrot` 多参考视频编辑）。
    - **旗舰电影档（33B，20–30 步）**：`MiniMaxAI/MiniMax-H3`（`fl2va` / `ref2va`）。
- **最高 60s 自动分段长视频 + 显式优先级续写队列**：
  - FL2VA 视频生成支持最高 **60s**，H3 按 5–15 秒分段，Wan 2.2 按 2–5 秒分段。多段合成时逐帧拼接、移除重复首帧，按目标时长调整帧时间和音轨节奏。单段保留模型原生帧数。
  - 在「显存模型优先 > 内存热待命」基础上支持 `HIGH > NORMAL > LOW` 显式优先级；长视频后续续写段自动提为 `HIGH` 连续跑完，首段/每段出片后立即可在线预览与单段下载，支持随时**提前中止并自动拼接已出片片段**。
- **全局外接多模态提示词润色（内置 MiniMax 官方 Prompt Skills）**：
  - 已移除笨重的本地 PE 权重，改为后端持久化的全局共享 OpenAI 兼容多模态 LLM（支持 Gemini / GPT-4o / 中转站等，API Key 仅脱敏展示）。
  - 内置 MiniMax 官方 H3 / H3-Image 场景化 Markdown Skills（覆盖 `T2VA/I2VA/FL2VA/L2VA/Ref2VA/ControlNet/Viggle/Image T2I/Image Edit`），自动注入画幅、时长、音效、模型能力与参考图缩略图，单次会话返回正向 + 负向提示词；支持在 `{cache_dir}/prompt_skills/` 热覆盖或追加 `custom_global.md`。
- **共享底座 + 三级状态池 + 硬上限资源预算**：
  - H3 图像和视频共享文本编码器，按硬件选择 8B ClipProj 或完整 32B，也可手动选择 4B ClipProj。智能加载按本次画质和最长分段估算资源。量化偏好用于后续新加载的权重，已驻留权重保留原精度。
- **CUDA 推理加速**：
  - 通过 Hugging Face `kernels` 加载预编译 Hub 注意力核（`sage_blackwell_hub` → `sage_hub` → `flash_4_hub` / `_flash_3_hub` / `flash_hub` → SDPA），配合 `TorchAO` INT8/FP8、Partial BlockSwap 或 Diffusers 换页，以及 TaylorSeer 或 MagCache。蒸馏模型与不超过 12 步的任务禁用残差跳步。

## Google Colab CUDA 一键部署

打开 [Colab Notebook](colab/H3_Combo_Colab.ipynb)，连接 GPU 运行时。Notebook 直接通过 HTTPS 下载 [GitHub main 源码压缩包](https://codeload.github.com/L-CodeSpace/h3-combo/tar.gz/refs/heads/main)，代码和锁文件来自同一提交。Colab 启动和后续更新均无需安装 Git。选择其他公开仓库时，请只填写你信任的 GitHub `owner/repo`，Notebook 会执行其中的代码。

| 单元 | 操作 |
| --- | --- |
| Cell 1 | 选择本地磁盘或 Google Drive，设置模型缓存、输出目录和可选的 Hugging Face 令牌。 |
| Cell 2 | 每次下载最新 `main.tar.gz` 到独立的 `/content/h3-source-*` 目录，读取归档 PAX 提交号，校验源码和必要文件，按 `uv.lock` 同步依赖并检查推理接口及 Flash 音视频采样时间表。准备成功才会尝试停止旧服务，忙碌时保留原服务。 |
| Cell 3 | 应用端口、推理引擎、下载、预加载、清理和提示词配置，启动服务并等待就绪。日志位于 `/content/h3_combo_server.log`。 |
| Cell 4 | 按需打开 Cloudflare、Gradio、Colab 内置代理或 ngrok。首次使用 Cloudflare 时会下载客户端。 |
| Cell 5 | 运行原有 CUDA 单项测试或选择 Tela 独立对比，自动预览并下载 ZIP。仅测试时可跳过 Cell 4。 |

**从旧版迁移** 时，旧监管进程可用原有更新 API 升级推理进程，仍沿用它启动时的更新方式。要让监管进程也改用压缩包，请在空闲时使用新版 Notebook 重新运行 Cell 2、3。旧的 `/content/h3-combo` 工作区不会被覆盖或删除。若换了 Colab 运行时先运行 Cell 1。Cell 3 启动独立监管进程监听原端口，推理服务通过私有 Unix socket 接入。以后只有更换监管进程本身时才需要重跑启动单元格。

**公网入口和测试**。重新运行启动单元后按需运行 Cell 4。带 FRP 的自定义 Notebook 会将新 Gradio 地址写入 `/content/tunnel_url.json`，原有 8001 重定向服务每次请求都会读取它。新运行时还要执行 FRP 单元格，映射远端 8888。仓库版不包含个人 FRP 配置。日常 API 更新不重建隧道，Cell 5 一键测试跟随当前生效版本。缓存、上传和产物目录与源码分开。

项目使用 [.python-version](.python-version) 选择 Python，由 [pyproject.toml](pyproject.toml) 维护 `colab` 依赖组和 HyperFlow 固定提交，由 [uv.lock](uv.lock) 固定解析结果。Notebook 内核负责交互、预览、下载和 Colab 内置代理。服务、外部代理、环境检查与测试命令均使用项目的 `.venv`。需要访问 GitHub 和 Python 包索引，首次同步可能下载 PyTorch 与 CUDA 依赖。锁文件缺失或与项目声明不一致时停止启动。

在项目根目录中可以单独启动推理服务。下列命令不带 Colab 监管进程，管理操作返回 409。

```bash
uv sync --locked --extra colab
uv run --locked --extra colab python -m h3_combo.colab
uv run --locked --extra colab h3-combo
```

**维护者更新流程**为修改源码、验证后推送到 `main`。调整依赖时执行 `uv lock` 并连同 `pyproject.toml` 提交 `uv.lock`，可用 `uv lock --check` 验证一致性。前端有变更时执行下方前端构建，并提交生成的 `src/h3_combo/web/index.html`。普通代码和依赖更新无需改动 Notebook 或另行发布安装包。

### Colab 更新和紧急重启

除版本查询外，下列接口均要求请求头 `X-H3-Admin-Secret` 与 Cell 3 的管理员密钥匹配，未设置密钥时禁用管理操作。请求使用现有服务地址。不接受远程仓库、分支或命令参数。

| 接口 | 行为 |
| --- | --- |
| `GET /system/version` | 查看推理进程启动时间、提交号及队列、加载、预取是否忙碌。独立启动时提交号为空。 |
| `GET /system/resources` | 管理员按需采集 GPU 0 整卡显存、系统可用内存、推理进程和子进程的 RSS（MiB）。普通状态中的 PyTorch 显存不包含独立 Tela 进程。整卡统计包含驱动和其他程序，无法读取时为 `null`。 |
| `GET /system/update/check` | 从 Cell 2 指定仓库的 main 压缩包头读取最新提交号，与当前提交比较。 |
| `POST /system/update` | 暂停接单，等待在途和排队任务完成。可传 `{"expected_commit":"完整的 40 位提交号"}`，与查询到的 main 不符则退出。同版本不重启。按确定的提交号下载 tar.gz 并核对 PAX 提交号，避免更新过程中分支移动导致版本混用。 |
| `POST /system/restart` | 等现有工作完成，按原配置重启当前版本。 |
| `POST /system/stop` | **紧急强制重启**。即使推理进程卡死，也直接中断运行、排队、预加载、预取和正在进行的更新。终止当前实例的推理和测试子进程，释放其内存及显存，启动最后通过检查的版本，本次跳过预加载。 |
| `POST /system/rollback` | 等现有工作完成，切换到本次会话保留的上一版。 |
| `GET /system/update/status` | 监管进程报告当前或最近一次操作的编号、阶段、当前和目标提交、上一版及错误。 |

管理 POST 返回 202 和 `operation_id` 后，轮询状态并核对编号。重复的在途请求返回同一个编号，冲突操作返回 409。紧急停止优先于普通操作。正常更新期间暂停新的写入请求（503），排队阶段仍可查询进度和下载已完成的产物。监管进程在独立目录按锁文件准备候选环境，切换期间推理接口短暂不可用。只有健康检查和提交号核对均通过才返回 `succeeded`。准备失败时原服务继续运行（`failed`），启动失败时恢复旧版（`rolled_back`）。若恢复也失败（`unavailable`），检查 `/content/h3_combo_server.log` 后重试紧急重启或重新运行 Cell 2、3。

**紧急停止会丢失未完成的工作**。重启后中断任务在历史中标为失败，需要重新提交。已完成的成片、磁盘权重缓存和配置保留。此操作不重启 Colab 内核，不回收其他程序或驱动占用的内存和显存。监管进程及入口必须可达。

### Colab Secret 自动读取

在 Colab 左侧的密钥面板添加下列名称，并开启当前笔记本的访问权限。表单中手填的值优先，留空或仅含空格时才尝试读取对应的 Secret。没有配置时沿用环境变量或服务默认值。拒绝访问或超时时只提示名称和错误类型，不输出密钥值。

| Secret 名称 | Notebook 表单 | 生效位置 |
| --- | --- | --- |
| `HF_TOKEN` | `HF_TOKEN` | Cell 1，Hugging Face 模型下载 |
| `BASE_URL` | `PROMPT_LLM_BASE_URL` | Cell 3，润色服务地址 |
| `API_KEY` | `PROMPT_LLM_API_KEY` | Cell 3，润色服务密钥 |
| `MODEL` | `PROMPT_LLM_MODEL` | Cell 3，润色模型 |
| `ADMIN_SECRET` | `ADMIN_SECRET` | Cell 3，全员产物视角和服务管理 API |

Cell 3 的 `PRELOAD_FEATURES`、`COMPONENT_REPO_OVERRIDES` 也可通过同名 Secret 指定。Cell 4 仅在选择 ngrok 时读取 `NGROK_AUTHTOKEN`。已有的润色配置优先于启动参数，如已在创作台保存过配置，请在设置中核对当前使用的地址和模型。

### Tela 生图和视频的随机程度

**随机程度** 控制噪声混合比例。默认 0%，主种子锁定在 42，保留原来的生成行为。点击骰子会抽取并锁定一个新种子，点击锁图标可改为每次随机。调整比例或种子不切换引擎。

| 随机程度 | 实际使用的噪声 |
|---|---|
| 0% | 只使用主种子 |
| 1%～99% | 从主种子与变化种子分别生成噪声，按比例球面插值（SLERP）。图像、视频、音频和采样器用到的各路噪声分别混合，只做一次推理。 |
| 100% | 只使用变化种子 |

想让同一画面产生小幅变化时，可锁定主种子，从 10% 开始尝试。若要逐档比较，先锁定两个种子。百分比表示噪声插值位置，不能保证人物或构图的相似度。历史任务的「复用」会恢复当次实际种子和比例。

两个提交接口都接受整数 `variation_strength`（0～100）和可选的 `variation_seed`（与 `seed` 同为 0～2⁵³−1）。比例大于 0 时，省略变化种子会自动抽取，变化种子范围不能包含主种子。批量生图在 0% 时逐张递增主种子，其他比例固定主种子并逐张递增变化种子。视频按提示词逐条提交，锁定的种子保持不变，解锁的种子每条重新抽取。实际参数见各任务的 `params_summary`。

中间比例使用 [Tela 0.6.1 SLERP 扩展](https://github.com/L-CodeSpace/h3-combo/releases/tag/tela-slerp-v0.6.1-1)，适用于 Linux x86_64 的 SM 8.9 显卡（包括 L4）。首次创作会自动缓存官方 cu128 包和扩展库，校验 SHA256 后加载。扩展沿用上游许可，原生源码修改和验证见 [native/tela](native/tela)，构建命令见 [手动构建流程](.github/workflows/tela-slerp.yml)。其他受支持显卡可使用 0% 和 100%。独立对比测试继续使用官方库。

### Tela 生图

在 Linux CUDA 工作台选择 **Tela 生图**，填写提示词、尺寸和起始种子，用滑块选择 1～10 张。每张图都是独立任务，输出 PNG。参考图编辑、遮罩、LoRA、Qwen、FLUX 和原有 Diffusers H3-Image 保留在 **更多图片**。首次使用请先卸载模型池中的模型并等待预下载结束。

主干为 H3-Image Pruned INT8，Euler 6 步，CFG 1。沿用权重内的 PDD 时间表，避免显式传入 `steps=6` 时被 Tela 的通用时间表覆盖。解码可选 Ostris FP16 或 H3-Image 原版 FP16。自定义组合可切换 32B W4A8 / INT8 文本编码器、Dense / Spark 注意力和原分辨率 / Spectral。Spark 至少需要 17 个 64-token 视觉块，1024×1024 只有 16 个，界面会禁用该选项。大图使用 `spark-min-rows=0` 放开默认行数门槛，实际稀疏路径仍由原生内核按步判定。两种技术的原理及参数参见 [Tela 0.6.1](https://github.com/sfumato-ai/tela/blob/v0.6.1/docs/cli.md)。

三个档位均使用 W4A8 文本编码器和 H3-Image 原版 FP16 解码器。旧的自定义配方省略新增字段时仍用 Ostris、原尺寸和未降噪输出。切换到任一新预设即可使用新参数。

| 档位 | 空间与注意力 | 输出处理 |
| --- | --- | --- |
| **高质量（默认）** | Dense，关闭 Spectral。参考 [H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) 的最小生成面积，小图等比放大至约 419 万像素，向上对齐 32，最长边限制 4736。极端比例可能达不到该面积。 | 需要缩小时用 Lanczos 恢复请求尺寸，再按局部 RGB 对比度抑制平坦区颗粒。低反差细纹也可能减弱。 |
| **均衡** | Dense，关闭 Spectral，直接按输出尺寸生成 | 保留原始纹理 |
| **极速** | 按输出尺寸启用 Spectral，达到 `image_fast_large_pixels`（12,582,912 像素）再叠加 Spark | 保留原始纹理，空间调度可能改变构图 |

自定义组合可独立选择 `decoder`（`h3-image-fp16` / `ostris`）、`canvas`（`min-4mp` / `native`）、`cleanup`（`flat` / `raw`）。`metrics.generation_size` 记录实际生成宽高，`flat_denoise` 标明是否执行平坦区处理，其时间包含在 `stage_wall_s.save` 里。视频不套用图片降噪。

L4 单图抽样，种子 1729，均未命中文本缓存。下面的秒数为 DiT / 生成，生成包含当次文本编码、解码和 PNG 保存，不含权重准备与装载。

| 尺寸与场景 | Dense | Spectral | Spark | Spark + Spectral |
| --- | ---: | ---: | ---: | ---: |
| 1024² 小熊猫 | 2.61 / 5.28 | 1.73 / 9.46 | 不适用 | 不适用 |
| 2048² 渔船 | 10.26 / 14.58 | 6.30 / 10.83 | 10.15 / 14.93 | 6.82 / 16.43 |
| 4096² 木屋 | 56.76 / 67.95 | 31.75 / 42.35 | 47.46 / 58.70 | 26.26 / 36.94 |

上表为修正 PDD 时间表之前的历史测速。1K Spectral 和 2K 叠加样本的文本编码分别为 6.77 秒、6.66 秒，其他样本大多约 1.7 秒。小图极速按去噪优势选取，单次总耗时可能受首次编码影响。4K 叠加样本 Tela 峰值 21.23 GiB，L4 不建议并行装载其它模型。

图片和视频共用单卡队列。同一用户的相同图片组合可跨尺寸复用引擎及会话内的文本缓存。切换组合、切换图视频、空闲到期或主动释放时回收引擎和临时缓存。切换用户时图片会话也会重建。主动释放使用 `POST /models/tela/unload`。

`POST /jobs/image/tela` 返回按种子排列的任务数组。宽高为 256～4736 的 32 倍数，总像素不超过 3552×4736。省略 `recipe` 使用高质量档。可从 `GET /benchmarks/options` 获取 `image_quality`、`image_balanced`、`image_fast`、`image_fast_large` 和 `image_spark_min_pixels`。示例请求如下。

```json
{
  "prompt": "A red panda on a mossy branch after rain, natural wildlife photograph",
  "width": 2048, "height": 2048, "seed": 1729, "count": 2,
  "variation_strength": 25, "variation_seed": 8961
}
```

用 `GET /jobs/{job_id}` 核对 `params_summary.tela_recipe`、`metrics.engine_reused`、`metrics.cache_hit` 和 `metrics.stage_wall_s`。下载使用该任务 `artifacts` 中的 `output.png`。缓存命中与复用引擎分开统计，首次下载与装载计入 `total_s`，排队时间不计入。

### Tela 连续视频创作

Linux x86_64 CUDA 创作台默认打开 **Tela 视频**。三个档位均使用 H3 Pruned INT8、Qwen3-VL 32B W4A8 和自动精炼器驻留。默认 720p（1280×768），可切换 480p（832×480）。每条约 5 秒，124 帧、24 fps、32 kHz 立体声。图生视频、长视频、HyperFlow 和 Wan 等功能仍在 **更多视频**，原有 `/jobs/video/generate` 的参数和默认模型保持兼容。

| 档位 | 技术组合 | 使用建议 |
| --- | --- | --- |
| **高质量（默认）** | AnyFlow 2.0 四步，Dense，关闭 Spectral，FP16 VAE | 优先背景稳定性与运动。解码和首次生成较慢。 |
| **均衡** | π-H3 四步，Dense，关闭 Spectral，DWD 直出 | 保留四步推理，省去视频 VAE 解码。 |
| **极速** | π-H3 1.5 两步，Spark 全程稀疏 + Spectral，DWD 直出 | 快速选构图。DWD 组合可能出现额外人声或配乐。 |

**可选超分**　在极速档的「自定义技术组合 → 视频超分」选择 **RelayVSR ×2**，或在视频组合测试中点「原生对比 RelayVSR ×2」。只支持 720p。API 使用 `/benchmarks/options` 的 `fast_tela` 配方，把 `upscaler` 从默认的 `none` 改成 `relayvsr-x2`，用于 `/jobs/video/tela` 的 `recipe` 或 `/jobs/benchmark` 的 `combinations`。其余配方和 480p 请求启用超分会返回 422。

启用后先用 640×384 生成，设 `spark-min-rows=0`，再把 RGB 帧直接传给独立的 [RelayVSR INT8 和 Flash VAE](https://huggingface.co/Comfy-Org/RelayVSR/tree/202c35eb0a5bb64b7017d5a09ea9acea87b7a081)，输出 1280×768，沿用 H3 的音轨，最后统一封装一次。首次需多下载约 4.93 GiB。H3 与超分引擎分别设 16 GiB 和 3 GiB 显存预算，同一会话复用两个引擎。低分辨率生成会改变构图，细纹理和运动细节需看成片。

L4 抽样使用雨夜电车、抛接面团、雪豹跃岩三条不同英文提示词，种子 1729，720p。各组后两条复用引擎，均未命中文本缓存。下表取这两条的平均秒数，生成包含编码、推理和封装。普通 Spark 沿用同卡同参数的历史样本。

| 两步注意力配置 | 首步 | 次步 | DiT 总计 | 生成 |
| --- | ---: | ---: | ---: | ---: |
| 普通 Spark，原分辨率 | 30.32 | 18.84 | 52.35 | 57.43 |
| 全程 Spark，原分辨率 | 18.66 | 17.72 | 39.65 | 46.81 |
| 全程 Spark + Spectral | 7.64 | 18.82 | 29.82 | 37.51 |

DiT 总计含步间开销。三组 Tela 峰值均为 19.38 GiB，极速档整卡采样最高 21,822 MiB。极速档首条总计 157.13 秒，其中装载 75.46 秒、文本编码 42.18 秒。以上仅供同规格对照。开启 Spectral 后，电车转弯不明显。可在自定义组合中选择原分辨率，或同时切回普通 Spark 还原旧极速配置。

1. 保持模型池空闲，使用 Tela 时将 Cell 3 的 `PRELOAD_FEATURES` 留空，并确认未通过同名 Secret 启用预加载。首次提交时自动准备权重和引擎。模型池已有模型时请先卸载，正在加载、预下载或对比时请等待完成。
2. 输入提示词后点击 **生成视频**。下一条可直接排队，也可在第一条完成后再提交。勾选 **每行生成一条视频** 可按非空行依次提交最多 10 条，使用相同组合和分辨率，种子遵循上述锁定设置。每条有独立任务 ID、进度、日志、取消操作和 MP4。提交中途报错会停止继续提交，请先核对作品库。
3. **自定义技术组合** 与组合测试共用兼容列表，创作入口仅显示 Tela 方案。相同完整组合和分辨率复用同一个子进程和原生引擎。提示词、种子可变，文本缓存关闭。改变组合或分辨率会在对应任务开始时释放旧引擎再装载。
4. 任务卡可查看是否复用、会话序号及耗时。队列空闲后默认保留 600 秒，可通过服务环境变量 `H3_TELA_IDLE_S` 调整，设为 0 时队列一空就释放。可点击 **释放驻留引擎**，也可使用模型管理的卸载全部空闲功能。通过工作台启动组合测试、加载其他模型或预下载时会释放空闲 Tela。队列仍有 Tela 任务时拒绝这些操作。取消运行中的任务、引擎异常或服务退出会回收子进程，后续任务按需重新装载。

**API 示例**　连续向 `POST /jobs/video/tela` 发送以下两个独立 JSON 请求。沿用现有 `X-H3-User-Id`、HTTP 202、进度订阅、产物和取消接口。

```json
{"prompt":"一辆黄色电车经过雨夜的街角，车轮溅起积水，伴随电铃声。","seed":42}
```

```json
{"prompt":"晨光照进厨房，面包师将面团抛起再接住，面粉在光线中飘散。","seed":43}
```

可选字段 `resolution` 为 `720p` 或 `480p`。可选的 `recipe` 取自 `GET /benchmarks/options` 的 `choices` 中模型为 `tela-int8` 或 `tela-w4a8` 的一项，省略时采用 `default_tela`（高质量）。`quality_tela`、`balanced_tela` 和 `fast_tela` 分别提供三个档位的完整组合。用 `GET /jobs/{job_id}` 核对 `params_summary.tela_recipe` 和 `metrics`。第二条相同配置的任务应显示 `engine_reused=true`、`session_run=2`（从空闲未装载开始）、`load_s=0`、`cache_hit=false`。检查两条成片是否分别符合各自提示词。原生推理返回后才有 `step_s` 和 `stage_wall_s`。字段 `elapsed_s` 含推理与封装，`total_s` 包括本次装载、校验和成片落盘，不含排队。引擎报告的 `tela_peak_gib` 与组合测试采样的整卡峰值口径不同。

`GET /system/status` 的 `queue.tela_resident` 表示引擎是否驻留，`tela_idle_remaining_s` 表示空闲回收剩余秒数。手动释放使用 `POST /models/tela/unload`。该引擎独立于 Diffusers 模型池，运行时及权重要求见[视频组合测试](#视频组合测试)。

### Colab 一键实测

- Cell 2 在 CPU 上调用 HyperFlow 的实际采样模块，核对 4、6、8 步的音视频时间表，无需下载模型。Flash 已经计算过偏移，视频和音频调度器均显式使用 `shift_provided_sigmas=False`。预检通过后仍需在 GPU 上验证完整生成。
- 使用独立测试前请先释放已驻留的 Tela 创作引擎。运行 Cell 1–3，服务就绪后直接运行 Cell 5，点击「开始 CUDA 实测」。可以跳过 Cell 4。勾选 `AUTO_RUN` 后执行 Cell 5 会直接运行 `PROFILE` 指定的方案，每组两轮。留空沿用 `flash-480p`。保活模式和测试按钮分开使用。
- 也可以在项目根目录的另一终端执行 `uv run --locked --extra colab python -m h3_combo.benchmark --port 8000 --profile flash-480p --runs 2 --output /content/h3_benchmarks`。Notebook 自动预览并下载 ZIP，命令行保留报告目录。若测试中途失败，检查报告中的 `error` 和已完成的轮次。
- 首次可能下载数十 GB 权重，请预留磁盘和 GPU 额度。若权重受限，需先取得模型访问权限并设置 Colab 密钥 `HF_TOKEN`。Drive 缓存建议预留 200 GB。测试遇到正在运行的任务、需要卸载其它模型、预算不足或 Mock 引擎时停止。
- 默认 `flash-480p` 连跑两次 832×480、5 秒、4 步，固定提示词且每轮种子递增。另可选 `flash-720p`、`wan-480p` 和 `h3-image`。测试会新增正常任务和成片，不会切换全局加速配置。
- 结果包包含 `report.json` 和已校验的成片。报告区分模型加载等待与推理墙钟时间，记录分阶段耗时、PyTorch 峰值显存、缓存命中和媒体规格。首轮可能已有缓存或包含编译开销，后续相对首轮倍率不能视作跨版本提速率。流式解码会核对帧数，H3 还核对 32 kHz 双声道。5 秒 H3 单段实际为 124 帧（约 5.17 秒）。
- 20B/33B FL2VA 的内置 Turbo 预设绑定 4 或 8 次去噪和 CFG 1.0。当前 H3 标准流水线不接收源视频和重绘强度。CUDA 模式隐藏高清精修按钮，直接通过 API 提交的精修任务会明确报错，避免丢弃原片重新生成。

### 视频组合测试

进入工作台顶部的 **组合测试**。使用 Linux x86_64 CUDA 环境，先卸载创作台已加载的模型，关闭预加载。每次只提交当前列表，串行执行 1–8 组，不会把所有选项逐一跑遍。每组使用新进程，组内连续生成，结束后释放资源。普通创作的加速设置不受影响。

- **双引擎对比** 默认用 HyperFlow 14B 6 步和 Tela INT8 + W4A8 文本编码器 + AnyFlow 2.0 4 步 + Spark 各生成一条，比较完整方案。
- **编码器对比** 固定 Tela INT8 主干、AnyFlow 4 步和 Spark，仅更换 32B 文本编码器的量化。
- **Spark × Spectral** 依次运行 Dense、仅 Spark、仅 Spectral、两者同时启用。也可以复制基线，自行构建两个单项及其组合。第一组作为基线，蓝色标出改动，前面的选择决定后续可用项。历史结果可复用组合和分辨率。

选择 480p 或 720p，每行一个不同的提示词，最多 5 条。留空随机抽取一个场景。各组共用同轮输入和种子，生成 124 帧带音频的文生视频。若关注加载复用，填写两行即可。当前仅支持文本输入，不支持参考视频或图片。首次可能需要下载数十 GiB 权重，成片和报告会保存在该任务下。

| 引擎与主干 | 文本编码 | 采样 | 注意力及驻留 | 解码 |
| --- | --- | --- | --- | --- |
| Tela INT8 或 W4A8（C++ / CUDA） | 32B INT8 或 W4A8 | AnyFlow 4 / 6 步、Turbo 4 步 | Dense / Spark，可叠加 Spectral。文本精炼器自动放置或放在主机 | 原版 INT8 / FP16 |
| Tela INT8 | 32B INT8 或 W4A8 | π-Flow 4 步 | Dense / Spark，关闭 Spectral，自动驻留 | DWD 四步适配器直出 |
| Tela INT8 | 32B INT8 或 W4A8 | π-Flow 2 步 | Dense / Spark / Spark 全程稀疏（仅此项可叠加 Spectral），自动驻留 | DWD 直出 |
| HyperFlow 14B（Diffusers） | ClipProj 4B / 8B | Flash 4 / 6 步 | 自动 | Light 12 层、Sol 24 层、原版 36 层 |

π-Flow 两步可对照普通 Spark（`attention="spark"`，首步 Dense）和全程稀疏（`attention="spark-full"`，`spark-warmup=0`、`spark-topk=0.2`）。后者参考 [π-H3 1.5 DWD 工作流](https://github.com/Lakonik/ComfyUI-piFlow/blob/main/workflows/pi-H3-1_5-DWD.json)，使用 [Tela 参数](https://github.com/sfumato-ai/tela/blob/v0.6.1/docs/cli.md) 实现。改变第一步可能影响构图与动作。

工作台的“技术来源与适用范围”列出公开测试出处。单项有数据不代表任意搭配都能在本机加速。以报告中的引擎参数、实际耗时与成片判断。HyperFlow 的编码器、步数或解码器回退时标记该组失败。Tela 记录传给原生库的参数，内核是否逐步使用稀疏路径由引擎决定。

**API 使用**　`GET /benchmarks/options` 返回 `choices` 中的合法组合、名称与来源。`POST /jobs/benchmark` 接收 `profile="custom"`、`resolution`、`combinations` 和可选 `runs`、`prompts`。例如下列请求仅执行四组各一条。自定义配置在工作台和项目 API 可用，独立 CLI 和 Colab Cell 5 仍使用固定方案。

```json
{
  "profile": "custom",
  "resolution": "720p",
  "combinations": [
    {"model":"tela-int8","encoder":"text-w4a8","sampler":"anyflow4","attention":"dense","spectral":"off","decoder":"vae-int8"},
    {"model":"tela-int8","encoder":"text-w4a8","sampler":"anyflow4","attention":"spark","spectral":"off","decoder":"vae-int8"},
    {"model":"tela-int8","encoder":"text-w4a8","sampler":"anyflow4","attention":"dense","spectral":"on","decoder":"vae-int8"},
    {"model":"tela-int8","encoder":"text-w4a8","sampler":"anyflow4","attention":"spark","spectral":"on","decoder":"vae-int8"}
  ]
}
```

`metrics.stacking` 比较各组所有场景的生成时间之和，不含装载和退出。`vs_base_pct` 为相对基线的耗时降幅，`vs_best_single_pct` 为相对更快单项的降幅，正数表明本次叠加进一步省时，负数表明变慢。只有基线、两个各改一个字段的单项和对应叠加组全部成功且无已报告的提示词缓存命中时才计算。单次抽样不能证明稳定增益，质量需查看各组成片。分组下载、装载和退出时间另见结果表及报告。

### 固定方案与共用任务接口

**直接使用项目 API。** 在 Linux x86_64 CUDA 实例启动项目并打开所需访问入口即可，无需执行 Cell 5。预加载列表、同名 Secret 和预加载快捷选项保持关闭或留空。快速比较 720p 选 `tela-ab`，每组生成一条，共两条视频。首次验证 480p 可选 `tela-quick`，每组两轮。请求使用服务的实际根地址，遇到域名跳转时请向跳转后的地址发送 POST。

```bash
BASE=http://127.0.0.1:8000
curl -fsS "$BASE/benchmarks/profiles"
curl -fsS "$BASE/jobs/benchmark" -H 'Content-Type: application/json' \
  -d '{"profile":"tela-ab"}'
```

- 提交返回 HTTP 202 和现有任务快照。可沿用 `X-H3-User-Id` 关联作品库。`tela-ab` 和 `custom` 默认每组 1 轮，可选 1–5 轮。其它方案和缓存测试默认每组 2 轮，可选 2–5 轮。默认按轮次切换提示词，各组同轮使用相同输入。非 CUDA、排队或推理中、模型加载或预下载中、模型池已有驻留组件时返回 409。测试不会主动卸载模型池的模型，会释放空闲的 Tela 创作引擎。
- 默认 `prompt_mode="varied"`，种子固定为 1729，每轮使用不同场景。可通过 `prompts` 指定与轮数相同的互异提示词，例如 `{"profile":"tela-480p","runs":2,"prompts":["黄出租车穿过雨夜的霓虹街道，路面有积水。","白围裙厨师抛起煎饼后用平底锅接住。"]}`。省略时使用内置样本。首轮生成可能含延迟初始化开销，后续轮次复用模型。普通对比向 Tela 传入 `encode-cache=off`，避免同一提示词在后续组跳过编码。
- 仅缓存对照使用 `prompt_mode="cache"`，固定提示词并从 1729 起逐轮递增种子。每个 Tela 组使用独立临时缓存目录，组内启用提示词缓存。可提供一条提示词，省略时使用内置湖面场景。API 以外的 Tela 对比默认也会切换场景，原有 CUDA 单项缓存测试保持不变。
- 整个方案占用队列中一个任务位。用 `GET /jobs/{job_id}` 查状态、`GET /jobs/{job_id}/events` 订阅进度，或在 `GET /system/logs` 中查任务 ID 前八位。运行阶段为 `benchmark`，`step/total_steps` 表示已校验和计划的轮数。顶部进度栏区分已校验轮数与当前阶段。下载按已传输字节显示，基线去噪按已完成步数显示。Tela 原生推理期间显示计划步数和任务用时，逐步计时在引擎返回后写入报告。任务按首个基线的 `feature_id` 归类，具体方案见 `params_summary.benchmark_profile`。
- 通过 `POST /jobs/{job_id}/cancel` 取消，等待任务进入终态后再加载模型。用 `GET /jobs/{job_id}/artifacts` 枚举文件，按返回的 `download_url` 下载单个成片或 `benchmark.zip`。报告和文件随任务保留，遵循相同的清理策略。失败或取消时保留已校验的轮次。任务的 `metrics.summary` 和 `metrics.paired` 提供已完成的汇总与同条件对照。

| 方案 | 按顺序执行的测试组 | 对比重点 |
| --- | --- | --- |
| `tela-ab` | B · HyperFlow 14B，S · Tela INT8 + AnyFlow 2.0 + Spark + W4A8 文本编码器 | 1280×768。B 用 6 步，S 用 [AnyFlow 2.0 默认的 4 步](https://github.com/sfumato-ai/tela/blob/v0.6.1/README.md#12--anyflow-20)。先退出 B 再装载 S，默认同一场景各生成一条。比较完整方案，无法单独归因于编码器或步数 |
| `tela-quick` | A · HyperFlow 14B，C · Tela INT8 + LightX2V Turbo | 832×480，4 步，先确认两条流程都能出片 |
| `tela-480p` | A、C、D · Tela W4A8 + Turbo | 增加 INT4 主干，INT8 合并 LoRA，W4A8 使用独立 LoRA 分支 |
| `tela-720p` | B · HyperFlow 14B，E0 · Tela Dense，E · Spark，F · Spark + Spectral | 1280×768，6 步。E0/E/F 共用同一份 INT8 主干、AnyFlow 2.0 适配器和采样配置 |
| `tela-dwd` | A、G · pi-H3 1.5 DWD 2 步、H · DWD 4 步 | 832×480，比较少步生成和解码 |
| `tela-image` | I0 · Diffusers H3-Image，I · Tela H3-Image + Ostris VAE | 1024×1024，6 步，PNG |
| `tela-turbo` | C0 · Diffusers Pruned 20B，C · Tela Pruned INT8 | 832×480，同为 LightX2V Turbo v1.2、4 步、CFG 1。权重格式、量化和编解码组件不同 |
| `tela-all` | A、B、C、D、E0、E、F、G、H、I0、I、C0、S | 全部 13 组，默认 26 个产物，建议先确认磁盘和可用时长 |

**运行与资源。** API 测试期间会阻止新的加载、预下载及其它对比测试。每组使用独立子进程，组内连续复用引擎，退出释放资源。基线通过进程内 FastAPI 调用真实 CUDA 队列，使用默认加速配置及独立任务目录，实际配置保存在报告中。Tela 直接调用原生库，不开新端口，不更改工作台推理引擎。

若使用独立命令行或 Cell 5，可直接选择上表方案。独立入口只检查工作台状态，不创建工作台对比任务，结果导出到独立目录。运行期间请保持工作台空闲。

Tela 创作和含 Tela 的对比方案按驱动选择 [Tela 0.6.1](https://github.com/sfumato-ai/tela/releases/tag/v0.6.1) 的 Linux 预编译包（R570 起使用 cu128，R580 起使用 cu134），校验 SHA256、GPU 内核和 C ABI。程序缓存于 `~/.cache/h3-combo/tela`。模型按[固定版本清单](src/h3_combo/tela_assets.py)下载到 Hugging Face 缓存，使用临时链接共享文件。仅 Tela 侧，`tela-ab` 首次约 39 GiB（其中 [W4A8 文本编码器](https://github.com/sfumato-ai/tela/blob/v0.6.1/README.md#optional-4-bit-qwen3-vl-32b-text-encoders) 约 13.71 GiB），quick 首次约 50 GiB，全套去重约 102 GiB，另需 Diffusers 基线、uv 环境和临时空间。建议 quick 预留 100 GiB，全套预留 240 GiB，实际取决于缓存命中。使用须遵守 [Tela 许可](https://github.com/sfumato-ai/tela/blob/v0.6.1/LICENSE) 和相应模型许可。

**读报告。** API 导出的 ZIP 使用分组前缀文件名，例如 `A-01-output.mp4`，独立入口按分组建目录。ZIP 包含 `report.json`、`summary.csv` 和各组所有通过校验的成片。预检失败可能仅有 JSON。单组失败会记录错误，空闲条件仍满足时继续后续组，最终标记整体失败并导出已有结果。每轮的提示词、种子与成片文件名见 `groups[].results[]`。建议按同轮比较运动连续性、细节、音画同步和耗时，自动校验只覆盖媒体规格及可解码性。

- `groups[].results[].metrics` 保留每轮推理至封装的耗时、阶段计时、逐步时间和缓存状态。Diffusers 的 `step_s` 是进度回调间隔，Tela 是原生步骤计时。Tela 的 `decode` 为音视频合计，`mux` 含 RGB/PCM 转换与 MP4 编码。Diffusers 能观测到的独立音视频解码调用耗时保存在 `call_wall_s`。
- 超分组的 `stage_wall_s` 记录 H3 和封装，超分阶段另见 `relayvsr.stage_wall_s`。`step_s` 仅列 H3 两步，`relayvsr.dit_step_s` 单列超分 DiT。`relayvsr.h3_s` 为 H3 渲染时间，`switch_s` 为帧交接耗时，`upscale_s` 为超分引擎渲染时间。三项合计为 `render_s`，不可再叠加阶段计时。
- Tela 的 `fetch_s` 是权重准备时间，`load_s` 是打开引擎的时间。Diffusers 的 `fetch_s` 是已观测到的组件预下载调用总耗时，可能包含缓存检查，部分包含在加载或生成中。各计时不可直接累加。显存和内存按约 0.5 秒间隔采样整卡和整机，可能漏掉瞬时峰值。
- `summary.csv` 和任务汇总中的 `first_s` 为首轮生成时间。首轮编码与准备、去噪、解码、混流分别见 `first_encode_s`、`first_dit_s`、`first_decode_s`、`first_mux_s`。HyperFlow 的编码阶段包含主干换入，细分见 `dit_prepare_s.resident_transfer`。`release_s` 从最后一条成片校验通过算到父进程观察到子进程退出，包含资源释放、进程退出与轮询等待。`total_s` 为整组墙钟用时。
- `warm_median_s` 排除首轮，单轮时留空，两轮时只取第二轮。仅 E0→E、E→F 对完整通过且各热轮缓存命中状态一致的组计算热轮耗时变化，反映请求的加速选项组合。其他组用于比较整体方案，不能归因于某个引擎或算子。Diffusers 0.44.0 与 Tela 的剪枝权重布局不同，未做相同二进制权重的跨引擎对照。

### 识别注意力回退和主干准备耗时

HyperFlow Flash 14B 官方 INT8 ConvRot 权重在 `OFFLOAD_STREAM` 下可使用 Diffusers 0.44.0 的 `disable_mmap=True` 预读 CPU 权重，供换提示词后重新上卡。此路径增加常驻内存需求，仅在主机内存预算达到权重估算的三倍、加载前可用内存达到两倍时启用。其余情况沿用原加载方式。实际收益需结合装载时间和后续换入时间判断。

在任务卡展开「注意力」查看本次推理配置。Wan 双专家分别显示高噪和低噪后端，长视频按段查看。Cell 5 在控制台输出诊断，`report.json` 的 `results[].metrics` 保留已完成的测量，失败任务也可查看。

- `attention_requested` 是用户请求，`attention_planned` 是硬件预选，`attention` 和 `attention_processors` 记录设置后从模型读回的处理器配置及数量。多种配置同时存在时显示 `mixed`，无法确认时显示 `unknown`。这些数据只反映处理器配置，不能证明每个 GPU 算子都使用了指定内核。
- Hub 明确报告无匹配构建时，服务在当前进程中跳过该后端并继续回退。重启后会重新探测。临时网络错误允许后续任务重试。配置失败的原因见 `attention_notes` 和服务日志。
- H3 双阶段任务用 `dit_handle_reused` 标记是否复用了主干对象。比较各轮 `dit_prepare_s` 中的 `bind_components`、`resident_transfer`、`cuda_sync` 和 `offload_setup`，可区分组件绑定、常驻权重迁移、同步等待和换页设置开销。只记录实际经过的步骤，计时沿用现有同步点。这些墙钟秒数包含在任务总耗时中，不能再与 `stage_wall_s` 相加。

## 本地快速启动（Mock 仿真模式，使用 `uv`）

```bash
uv sync --locked --extra dev
H3_ENGINE_MODE=mock uv run --locked --extra dev h3-combo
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
