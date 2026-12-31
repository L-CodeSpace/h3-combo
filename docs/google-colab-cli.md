# 使用 `google-colab-cli` 无浏览器部署与运维 H3-Combo

[`googlecolab/google-colab-cli`](https://github.com/googlecolab/google-colab-cli) 是 Google Colab 官方开源的命令行工具，支持脱离浏览器直接按需分配 GPU（`L4` / `T4` / `A100` / `H100`）运行时、远程执行脚本、传输文件、查看计算单元实时余额与消耗速率，以及在闲置后一键释放实例停止扣费。

> 适合场景：**下次直接从本机终端或轻量 Linux VPS 一键拉起 H3-Combo**，无需手动打开浏览器逐格点 Cell，也便于接入按需唤醒、闲置自动停机与夜间维护网关。
>
> 完整环境变量、两阶段权重预下载与 FRP 参数说明见 **[启动配置参数参考文档](startup-config-reference.md)**；本地一键启动脚本位于 [colab/launch_cli.ps1](../colab/launch_cli.ps1)（读取本机忽略文件 `.env.colab.local`）。

---

## 1. 安装与登录认证

推荐使用 `uv` 全局安装（无需新建虚拟环境）：

```bash
uv tool install google-colab-cli
colab version
```

> **平台说明**：官方声明原生支持 **Linux / macOS**；实测 `v0.8.1` 在 **Windows PowerShell** 下也可直接运行核心会话管理与执行命令（若遇终端/SSH 兼容问题可放 WSL2 或 Linux VPS 运行）。

首次运行任意需要鉴权的命令（如 `colab sessions`）会自动触发 Google OAuth 2.0 登录流程：

```bash
colab sessions
```

按终端打印的官方授权链接在浏览器确认授权，粘贴返回的 Authorization Code 即可。认证凭据会持久化保存在本机系统凭据库中，后续命令无需重复登录；如需切换账号执行 `colab logout`。

如需通过 Google Cloud ADC（Application Default Credentials）无交互授权：

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
colab --auth adc sessions
```

---

## 2. 常用运维命令速查

| 分类 | 命令 | 说明 |
| --- | --- | --- |
| **查看余额与速率** | `colab usage` | 查看当前剩余计算单元（Compute Units）、实时小时消耗速率（如 L4 `2.73/hr`）及活跃实例数 |
| **查看在线实例** | `colab sessions` | 列出当前账号下全部在线 Colab 实例（含浏览器网页创建的 `[?]` 实例） |
| **查看本机会话** | `colab status [-s NAME]` | 查看由本机 CLI 创建的命名会话硬件与状态 |
| **按需开机** | `colab new -s h3-l4 --gpu L4` | 分配一台命名 L4 GPU 运行时（可选 `T4` / `L4` / `G4` / `A100` / `H100`；`T4`/`A100`/`CPU` 支持 `--high-mem`） |
| **远程执行脚本** | `colab exec -s h3-l4 --timeout 0 -f script.py` | 自动读取本地 `.py`/`.ipynb` 发送到远端内核执行（支持 `--env KEY=VALUE` 传参；行内代码通过管道传给 stdin） |
| **一次性运行并关机** | `colab run --gpu L4 --timeout 0 --env KEY=VAL script.py` | 自动建机 → 执行脚本 → 退出后自动释放 VM（`--timeout` 默认 30s 无输出超时，长任务务必设 `0`；加 `--keep` 可退出后保留机器） |
| **远程关机释放** | `colab stop -s <NAME 或 endpoint>` | 销毁指定实例并立即停止计算单元扣费（支持直接传 `[?]` 实例的 endpoint ID，如 `gpu-l4-s-...`） |
| **远程文件操作** | `colab ls` / `upload` / `download` / `rm` | 浏览或收发远端 `/content` 文件 |
| **挂载 Drive** | `colab drivemount -s h3-l4` | 将 Google Drive 挂载到 `/content/drive`（可用于持久化模型权重缓存） |
| **交互 Shell / SSH** | `colab ssh -s h3-l4 [-- CMD]` | 通过 WebSocket SSH 连入远端或执行单次 Shell 命令 |
| **导出日志** | `colab log -s h3-l4 -o run.md` | 导出会话执行历史（支持 `.ipynb` / `.md` / `.txt` / `.jsonl`） |

> **`[?]` 标记说明**：在 `colab sessions` 输出中，带 `[?]` 前缀的实例表示由浏览器 Colab 网页或其他机器创建（未登记在本机 `~/.config/colab-cli/sessions.json`），但依然可以直接用 `colab stop -s <endpoint>` 远程停止。

---

## 3. 用 `google-colab-cli` 一键启动部署 H3-Combo

### 方式一：前台守护模式（推荐 — 自带保活 + 闲置自动关机）

在本地新建启动脚本 `deploy_h3_colab.py`（复用项目 `colab/runtime.py` 同源下载与热更新监管流程）：

```python
import gzip
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

# ===== 可通过 colab run/exec 的 --env KEY=VALUE 注入，避免明文写进脚本 =====
GITHUB_REPO = os.environ.get("GITHUB_REPO", "L-CodeSpace/h3-combo")
PORT = int(os.environ.get("H3_PORT", "8000"))
TUNNEL_PROVIDER = os.environ.get("TUNNEL_PROVIDER", "gradio")  # cloudflare | gradio | ngrok
HF_TOKEN = os.environ.get("HF_TOKEN", "")
ADMIN_SECRET = os.environ.get("ADMIN_SECRET", "")
PROMPT_LLM_BASE_URL = os.environ.get("PROMPT_LLM_BASE_URL", "")
PROMPT_LLM_API_KEY = os.environ.get("PROMPT_LLM_API_KEY", "")
PROMPT_LLM_MODEL = os.environ.get("PROMPT_LLM_MODEL", "")
IDLE_STOP_MINUTES = int(os.environ.get("IDLE_STOP_MINUTES", "45"))  # 0 表示不自动退出

# 1. 准备缓存与输出目录
cache_root = Path("/content/h3_combo_cache")
output_root = Path("/content/h3_outputs")
cache_root.mkdir(parents=True, exist_ok=True)
output_root.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env.update(
    {
        "HF_HOME": str(cache_root),
        "H3_CACHE_DIR": str(cache_root),
        "H3_OUTPUT_DIR": str(output_root),
        "H3_UPLOAD_DIR": "/content/h3_uploads",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HUB_DISABLE_XET": "1",
        "H3_ENGINE_MODE": "cuda",
        "H3_HOST": "0.0.0.0",
        "H3_PORT": str(PORT),
        "H3_TELA_IDLE_S": "600",
        "H3_OUTPUT_TTL_HOURS": "24",
        "H3_OUTPUT_MAX_GB": "20",
    }
)
if HF_TOKEN:
    env["HF_TOKEN"] = env["H3_HF_TOKEN"] = HF_TOKEN
if ADMIN_SECRET:
    env["H3_ADMIN_SECRET"] = ADMIN_SECRET
if PROMPT_LLM_BASE_URL:
    env["H3_PROMPT_LLM_BASE_URL"] = PROMPT_LLM_BASE_URL
if PROMPT_LLM_API_KEY:
    env["H3_PROMPT_LLM_API_KEY"] = PROMPT_LLM_API_KEY
if PROMPT_LLM_MODEL:
    env["H3_PROMPT_LLM_MODEL"] = PROMPT_LLM_MODEL

# 2. 下载最新 main.tar.gz 并按 uv.lock 准备环境
if not shutil.which("uv"):
    installer = subprocess.check_output(["curl", "-LsSf", "https://astral.sh/uv/install.sh"])
    subprocess.run(["sh"], input=installer, check=True)
    os.environ["PATH"] = f"{Path.home() / '.local' / 'bin'}:{os.environ.get('PATH', '')}"
    env["PATH"] = os.environ["PATH"]

url = f"https://codeload.github.com/{GITHUB_REPO}/tar.gz/refs/heads/main?t={time.time_ns()}"
print(f"下载 {GITHUB_REPO} main.tar.gz ...", flush=True)
with urllib.request.urlopen(url, timeout=60) as resp:
    raw = gzip.GzipFile(fileobj=io.BytesIO(resp.read())).read()

source = tempfile.TemporaryDirectory(prefix="h3-source-", dir="/content")
root = Path(source.name)
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
    member = archive.getmember(GITHUB_REPO.split("/")[1] + "-main/src/h3_combo/source_archive.py")
    with tempfile.TemporaryDirectory() as tmp:
        helper = Path(tmp) / "source_archive.py"
        with archive.extractfile(member) as fh:
            helper.write_bytes(fh.read())
        tools = runpy.run_path(str(helper))
    commit = tools["unpack"](archive, root, GITHUB_REPO)

print(f"源码就绪: {commit[:12]} -> {root}", flush=True)
runtime = runpy.run_path(str(root / "colab/runtime.py"))["ColabRuntime"](source)
runtime.prepare()
tools["validate"](root, GITHUB_REPO, commit)

# 3. 启动 H3-Combo 服务与公网隧道（同步写入 /content/tunnel_url.json）
runtime.start(env)
runtime.wait_ready()
public_url = runtime.open_tunnel(PORT, TUNNEL_PROVIDER)
print(f"=== H3-Combo 已就绪: {public_url} ===", flush=True)

# 4. 前台心跳循环：维持 Jupyter 内核活跃自动保活，并在闲置超时后优雅退出释放 VM
idle_since = None
status_url = f"http://127.0.0.1:{PORT}/system/status"
while True:
    time.sleep(60)
    try:
        with urllib.request.urlopen(status_url, timeout=5) as resp:
            st = json.load(resp)
        q = st.get("queue", {})
        busy = bool(q.get("running_feature") or q.get("total_queued"))
    except Exception as exc:
        print(f"[心跳] 状态探测异常: {exc}", flush=True)
        continue

    if busy:
        idle_since = None
        print(
            f"[心跳 {time.strftime('%H:%M:%S')}] 忙碌中 | running={q.get('running_feature')} "
            f"queued={q.get('total_queued')}",
            flush=True,
        )
    else:
        if idle_since is None:
            idle_since = time.monotonic()
        idle_min = (time.monotonic() - idle_since) / 60.0
        print(
            f"[心跳 {time.strftime('%H:%M:%S')}] 空闲 {idle_min:.1f} 分钟 | {public_url}",
            flush=True,
        )
        if IDLE_STOP_MINUTES > 0 and idle_min >= IDLE_STOP_MINUTES:
            print(f"连续空闲达到 {IDLE_STOP_MINUTES} 分钟，自动停止并释放 L4 运行时。", flush=True)
            runtime.stop()
            break
```

在终端一行启动（`--timeout 0` 关闭默认 30s 无输出超时，`--env` 注入密钥）：

```bash
# 运行期间自动保活；脚本因闲置退出后自动销毁释放 L4 停止扣费
colab run --gpu L4 --timeout 0 \
  --env HF_TOKEN="hf_xxx" \
  --env ADMIN_SECRET="your_admin_secret" \
  --env TUNNEL_PROVIDER="gradio" \
  --env IDLE_STOP_MINUTES="45" \
  deploy_h3_colab.py

# 如希望脚本退出后先保留机器便于排查日志，可加 --keep -s h3-l4
colab run --gpu L4 --timeout 0 --keep -s h3-l4 deploy_h3_colab.py
```

---

### 方式二：持久命名会话模式（适合分步调试或配合外部网关控制）

```bash
# 1. 创建命名 L4 会话
colab new -s h3-l4 --gpu L4

# 2. 部署启动（--timeout 0 避免 30s 默认超时）
colab exec -s h3-l4 --timeout 0 \
  --env HF_TOKEN="hf_xxx" \
  --env ADMIN_SECRET="your_admin_secret" \
  -f deploy_h3_colab.py

# 3. 随时查看余额或通过 stdin 管道查看远端日志
colab usage
echo '!tail -n 50 /content/h3_combo_server.log' | colab exec -s h3-l4

# 4. 用完立刻停机止损
colab stop -s h3-l4
```

---

## 4. 保活原理、FRP 联动与省钱实践

### 4.1 保活原理（Activity-Based Liveness）
- `google-colab-cli` 已移除早期的后台 ping 守护进程，现由 Colab 后端根据 **Jupyter 内核活跃度** 自动保活，并在代理 Token 过期前 5 分钟自动续期。
- **避坑点**：如果仅用 `colab exec` 把 `uvicorn` 扔到后台进程后就结束该次执行，Jupyter 内核会立刻进入 `idle` 状态，即使后台服务仍在运行也可能被 Colab 闲置回收。
- **推荐做法**：
  - 使用方式一的**前台心跳循环**（每 60 秒打印一次状态）；
  - 或在方式二中，由外部网关每隔 **10–15 分钟** 通过 `colab exec -s h3-l4` 探一次本地 `/system/status`，既刷新内核活跃度，又可判定是否达到闲置关机阈值。

### 4.2 与 FRP 302 固定入口无缝联动
- `ColabRuntime.open_tunnel()` 每次建立公网隧道时会自动原子写入 `/content/tunnel_url.json`（含 `public_url`），同端口重启服务时也会自动保活现有隧道不断链。
- 在 `deploy_h3_colab.py` 启动完隧道后顺带拉起独立后台的 `frpc` 与 302 重定向服务，即可在每次 `colab new` / `colab run` 重新开卡后自动把固定入口指向最新高速随机域名。

### 4.3 小团队成本优化建议
1. **合理设置闲置窗口（建议 30–60 分钟）**：`colab stop` 释放实例会销毁 `/content` 本地盘，下次新开卡需要重新下载 40–100 GB 模型权重（耗时数分钟），因此不要设 5 分钟短空闲就频繁开关机，也避免撞到 `runtimes.create` 的每小时/每日创建频率配额。
2. **善用热更新代替重启实例**：开机部署完成后，后续升级 H3-Combo 代码直接调用管理员接口 `POST /system/update` 即可在 10 秒内无中断热更新，无需重跑 `colab new` 或重下权重。
3. **单次最长时长上限**：Colab 单台 VM 存在平台级连续运行上限（通常 12 小时，Pro 最高 24 小时），建议结合凌晨维护时段自动停机释放计算单元。

---

## 5. 类 SSH 远程执行单条命令（`colab ssh -- CMD`）

CLI 创建的命名会话支持原生 WebSocket SSH，前置只需本机有一对密钥（默认读 `~/.ssh/id_ed25519.pub`，没有可执行 `ssh-keygen -t ed25519`）：

```powershell
# 1. 远程执行单条命令（类似 wsl pwd；仅 1 个本机会话时可省略 -s）
colab ssh -s h3-l4 -- pwd
colab ssh -s h3-l4 -- nvidia-smi
colab ssh -s h3-l4 -- tail -n 40 /content/h3_combo_server.log

# 2. 进入交互式远端终端（落到 /content）
colab ssh -s h3-l4

# 3. 写入 ~/.ssh/config 后可直接 ssh / scp / VS Code Remote-SSH
# Host colab-l4
#     User root
#     ProxyCommand colab ssh --proxy-mode -s h3-l4 --gpu L4

# 4. 免 SSH 密钥替代（通过 Jupyter 内核管道执行 Shell）
'!nvidia-smi' | colab exec -s h3-l4
```

> 注意：网页端打开的 `[?]` 实例未登记在本机 `sessions.json`，不能直接 `colab ssh` 或 `colab exec`，但可用 `colab stop -s <endpoint>` 远程关闭。

---

## 6. 常见排查

- **开卡超时（`ReadTimeout`）**：可调大请求超时环境变量 `COLAB_CLI_REQUEST_TIMEOUT=300` 后重试，并用 `colab sessions` 核对是否已有残留实例。
- **清理孤立实例**：如网页端遗忘关闭或本机断网留下未释放机器，执行 `colab sessions` 查到 `[?] gpu-l4-...` 后运行 `colab stop -s gpu-l4-...` 即可立即止损。
- **Linux 无桌面 Keyring 报错**：在无头 Linux VPS 上运行若提示 `SecretService` 不可用，可先解锁 keyring 或改用 `--auth adc`（`gcloud auth application-default login`）。
