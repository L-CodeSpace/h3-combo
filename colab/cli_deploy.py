"""面向 google-colab-cli 的远端一键部署脚本（服务 + 公网隧道 + 独立 302/FRP + 两阶段权重预载）。"""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _env(name: str, default: str = "") -> str:
    val = os.environ.get(name)
    return val.strip() if val is not None and val.strip() else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _ensure_uv(env: dict[str, str]) -> None:
    if shutil.which("uv"):
        return
    print("未检测到 uv，正在安装...", flush=True)
    installer = subprocess.check_output(["curl", "-LsSf", "https://astral.sh/uv/install.sh"])
    subprocess.run(["sh"], input=installer, check=True)
    extra_bin = str(Path.home() / ".local" / "bin")
    os.environ["PATH"] = f"{extra_bin}:{os.environ.get('PATH', '')}"
    env["PATH"] = os.environ["PATH"]


def _extract_source_archive(raw: bytes, root: Path, repo: str) -> tuple[dict[str, Any], str]:
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        if not re.fullmatch("[a-f0-9]{40}", archive.pax_headers.get("comment", "")):
            raise ValueError("GitHub 源码包缺少提交号")
        member = archive.getmember(repo.split("/")[1] + "-main/src/h3_combo/source_archive.py")
        if not member.isreg() or member.issparse() or member.size > 256 * 1024:
            raise ValueError("部署脚本无效")
        with tempfile.TemporaryDirectory() as tmp:
            helper = Path(tmp) / "source_archive.py"
            extracted = archive.extractfile(member)
            assert extracted is not None
            helper.write_bytes(extracted.read())
            tools = runpy.run_path(str(helper))
        commit = str(tools["unpack"](archive, root, repo))
    return tools, commit


def _download_and_prepare(repo: str) -> tuple[Any, Path]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*", repo):
        raise ValueError("GITHUB_REPO 必须为 owner/repo 格式")
    url = f"https://codeload.github.com/{repo}/tar.gz/refs/heads/main?t={time.time_ns()}"
    print(f"下载 {repo} main.tar.gz ...", flush=True)
    with urllib.request.urlopen(url, timeout=60) as resp:
        data = resp.read(32 * 1024**2 + 1)
    if len(data) > 32 * 1024**2:
        raise ValueError("源码压缩包过大")
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        raw = stream.read(128 * 1024**2 + 1)
    if len(raw) > 128 * 1024**2:
        raise ValueError("源码包超过解压限制")

    source = tempfile.TemporaryDirectory(prefix="h3-source-", dir="/content")
    root = Path(source.name)
    try:
        tools, commit = _extract_source_archive(raw, root, repo)
        print(f"源码就绪: {repo} @ {commit[:12]} ({root})", flush=True)
        runtime = runpy.run_path(str(root / "colab/runtime.py"))["ColabRuntime"](source)
        runtime.prepare()
        tools["validate"](root, repo, commit)
    except BaseException:
        source.cleanup()
        raise
    else:
        return runtime, root


def _start_redirect_and_frp(tunnel_json_path: Path) -> None:
    server_addr = _env("FRP_SERVER_ADDR")
    server_port = int(_env("FRP_SERVER_PORT", "7000"))
    auth_token = _env("FRP_AUTH_TOKEN")
    proxy_name = _env("FRP_PROXY_NAME", "h3-combo-redirect")
    local_ip = _env("FRP_LOCAL_IP", "127.0.0.1")
    local_port = int(_env("FRP_LOCAL_PORT", "8001"))
    remote_port = int(_env("FRP_REMOTE_PORT", "8888"))

    if not server_addr:
        print("FRP_SERVER_ADDR 为空，跳过 FRP 启动。", flush=True)
        return

    redirect_script = Path("/content/h3_redirect_server.py")
    redirect_log = Path("/content/h3_redirect_server.log")
    redirect_script.write_text(
        f"""import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOCAL_IP = {local_ip!r}
LOCAL_PORT = {local_port!r}
TUNNEL_JSON_PATH = {str(tunnel_json_path)!r}

class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

class RedirectHandler(BaseHTTPRequestHandler):
    def _redirect(self):
        p = Path(TUNNEL_JSON_PATH)
        if not p.exists():
            self.send_response(503)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write("tunnel_url.json 不存在，请先启动公网隧道。".encode("utf-8"))
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            target = data.get("public_url", "").strip().rstrip("/")
        except Exception as exc:
            self.send_response(500)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(f"读取 tunnel_url.json 失败: {{exc}}".encode("utf-8"))
            return
        if not target:
            self.send_response(503)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write("公网隧道未启动或已停止。".encode("utf-8"))
            return
        self.send_response(302)
        self.send_header("Location", target + self.path)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()

    do_GET = _redirect
    do_HEAD = _redirect
    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    ReusableThreadingHTTPServer((LOCAL_IP, LOCAL_PORT), RedirectHandler).serve_forever()
""",
        encoding="utf-8",
    )

    subprocess.run(["pkill", "-f", str(redirect_script)], check=False)
    time.sleep(0.5)
    with redirect_log.open("w", encoding="utf-8") as rlog:
        subprocess.Popen(
            [sys.executable, str(redirect_script)],
            stdout=rlog,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(
        f"独立后台 302 服务已启动: http://{local_ip}:{local_port} -> {tunnel_json_path}", flush=True
    )

    frp_dir = Path("/content/frp")
    frpc_bin = frp_dir / "frpc"
    frp_cfg = Path("/content/frpc.toml")
    frp_log = Path("/content/frpc.log")
    if not frpc_bin.exists():
        frp_dir.mkdir(parents=True, exist_ok=True)
        version = "0.61.1"
        try:
            req = urllib.request.Request(
                "https://api.github.com/repos/fatedier/frp/releases/latest",
                headers={"User-Agent": "H3-Combo-Colab-FRP"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                version = json.loads(resp.read().decode("utf-8"))["tag_name"].lstrip("v")
        except Exception:
            pass
        tar_name = f"frp_{version}_linux_amd64.tar.gz"
        dl_url = f"https://github.com/fatedier/frp/releases/download/v{version}/{tar_name}"
        tar_path = Path(f"/content/{tar_name}")
        print(f"正在下载 frp v{version} ...", flush=True)
        urllib.request.urlretrieve(dl_url, tar_path)
        with tarfile.open(tar_path, "r:gz") as tar:
            for member in tar.getmembers():
                if member.name.endswith("/frpc"):
                    member.name = "frpc"
                    tar.extract(member, frp_dir)
                    break
        os.chmod(frpc_bin, 0o755)
        tar_path.unlink(missing_ok=True)

    frp_cfg.write_text(
        f'''serverAddr = "{server_addr}"
serverPort = {server_port}
auth.method = "token"
auth.token = "{auth_token}"

transport.poolCount = 5
transport.tcpMux = false
transport.tcpMuxKeepaliveInterval = 30

[[proxies]]
name = "{proxy_name}"
type = "tcp"
localIP = "{local_ip}"
localPort = {local_port}
remotePort = {remote_port}
transport.useCompression = true
transport.useEncryption = false
''',
        encoding="utf-8",
    )

    subprocess.run(["pkill", "-f", str(frpc_bin)], check=False)
    time.sleep(0.8)
    with frp_log.open("w", encoding="utf-8") as log_f:
        subprocess.Popen(
            [str(frpc_bin), "-c", str(frp_cfg)],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    connected = False
    for _ in range(12):
        time.sleep(1)
        if frp_log.exists():
            logs = frp_log.read_text(encoding="utf-8", errors="ignore")
            if "start proxy success" in logs:
                connected = True
                break
            if "login to server failed" in logs or "already exists" in logs.lower():
                break

    if connected:
        print(
            f"FRP 穿透就绪: http://{server_addr}:{remote_port} -> {local_ip}:{local_port}",
            flush=True,
        )
    else:
        tail = (
            frp_log.read_text(encoding="utf-8", errors="ignore")[-800:] if frp_log.exists() else ""
        )
        print(
            f"警告: FRP 未在 12s 内报告成功（若旧机仍占同名代理，请先停旧机），日志:\n{tail}",
            flush=True,
        )


def _start_two_stage_prefetch(port: int) -> None:
    s1_raw = _env("PREFETCH_STAGE1_BUNDLES")
    s2_raw = _env("PREFETCH_STAGE2_BUNDLES")
    if not s1_raw and not s2_raw:
        return

    prefetch_script = Path("/content/h3_prefetch_worker.py")
    prefetch_log = Path("/content/h3_prefetch_worker.log")
    prefetch_script.write_text(
        f"""import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:{port}"
S1_RAW = {s1_raw!r}
S2_RAW = {s2_raw!r}

def _get(path):
    with urllib.request.urlopen(BASE + path, timeout=15) as resp:
        return json.load(resp)

def _post_prefetch(bundle_id):
    req = urllib.request.Request(
        BASE + "/system/weights/prefetch",
        data=json.dumps({{"bundle_id": bundle_id}}).encode("utf-8"),
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.load(resp)

def _wait_idle():
    while True:
        st = _get("/system/weights")
        if not st.get("downloading"):
            return st
        time.sleep(3)

def main():
    info = _get("/system/weights")
    all_ids = [b["bundle_id"] for b in info.get("bundles", [])]
    token_ok = bool(info.get("hf_token_configured"))
    gated_ids = {{b["bundle_id"] for b in info.get("bundles", []) if b.get("gated")}}

    s1 = [x.strip() for x in S1_RAW.split(",") if x.strip() and x.strip() in all_ids]
    if S2_RAW.strip().upper() == "ALL":
        s2 = [bid for bid in all_ids if bid not in s1]
    else:
        s2 = [
            x.strip()
            for x in S2_RAW.split(",")
            if x.strip() and x.strip() in all_ids and x.strip() not in s1
        ]

    plan = [("阶段 1（主力包）", s1), ("阶段 2（其余包）", s2)]
    for stage_name, ids in plan:
        if not ids:
            continue
        print(f"=== 开始权重预下载: {{stage_name}} -> {{ids}} ===", flush=True)
        for bid in ids:
            if bid in gated_ids and not token_ok:
                print(f"跳过门控权重 {{bid}}（未配置 HF_TOKEN）", flush=True)
                continue
            _wait_idle()
            try:
                _post_prefetch(bid)
            except urllib.error.HTTPError as exc:
                print(f"预下载 {{bid}} 返回 HTTP {{exc.code}}，跳过。", flush=True)
                continue
            fin = _wait_idle()
            err = fin.get("last_error")
            print(f"预下载完成: {{bid}} | msg={{fin.get('message')}} | err={{err}}", flush=True)
    print("=== 两阶段权重预下载全部完成 ===", flush=True)

if __name__ == "__main__":
    main()
""",
        encoding="utf-8",
    )

    subprocess.run(["pkill", "-f", str(prefetch_script)], check=False)
    with prefetch_log.open("w", encoding="utf-8") as plog:
        subprocess.Popen(
            [sys.executable, str(prefetch_script)],
            stdout=plog,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(
        f"后台两阶段权重预下载已启动（Stage1={s1_raw or '无'}, Stage2={s2_raw or '无'}），"
        f"进度日志：{prefetch_log}",
        flush=True,
    )


def main() -> None:
    repo = _env("GITHUB_REPO", "L-CodeSpace/h3-combo")
    port = int(_env("H3_PORT", "8000"))
    tunnel_provider = _env("TUNNEL_PROVIDER", "cloudflare")
    ngrok_token = _env("NGROK_AUTHTOKEN")
    tunnel_json_path = Path(_env("TUNNEL_JSON_PATH", "/content/tunnel_url.json"))

    cache_root = Path(_env("H3_CACHE_DIR", "/content/h3_combo_cache"))
    output_root = Path(_env("H3_OUTPUT_DIR", "/content/h3_outputs"))
    upload_root = Path(_env("H3_UPLOAD_DIR", "/content/h3_uploads"))
    cache_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    upload_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("HF_HOME", str(cache_root))
    env["H3_CACHE_DIR"] = str(cache_root)
    env["H3_OUTPUT_DIR"] = str(output_root)
    env["H3_UPLOAD_DIR"] = str(upload_root)
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env["H3_ENGINE_MODE"] = _env("H3_ENGINE_MODE", "cuda")
    env["H3_HOST"] = _env("H3_HOST", "0.0.0.0")
    env["H3_PORT"] = str(port)
    env["H3_TELA_IDLE_S"] = str(max(60, int(_env("H3_TELA_IDLE_S", "600"))))
    env["H3_OUTPUT_TTL_HOURS"] = _env("H3_OUTPUT_TTL_HOURS", "24")
    env["H3_OUTPUT_MAX_GB"] = _env("H3_OUTPUT_MAX_GB", "20")
    hf_token = _env("HF_TOKEN") or _env("H3_HF_TOKEN")
    if hf_token:
        env["HF_TOKEN"] = env["H3_HF_TOKEN"] = hf_token

    _ensure_uv(env)
    previous = globals().get("h3")
    runtime, _ = _download_and_prepare(repo)
    if previous is not None:
        with contextlib.suppress(Exception):
            previous.stop()

    globals()["h3"] = runtime
    server_proc = runtime.start(env)

    def _watch_exit() -> None:
        code = server_proc.wait()
        print(f"[H3-Combo Watchdog] 后端已退出 exit_code={code}", flush=True)

    threading.Thread(target=_watch_exit, daemon=True).start()
    runtime.wait_ready()

    public_url = runtime.open_tunnel(port, tunnel_provider, ngrok_token)
    _atomic_write_json(
        tunnel_json_path,
        {
            "public_url": public_url.rstrip("/"),
            "provider": tunnel_provider,
            "port": port,
            "updated_at": datetime.now(UTC).isoformat(),
        },
    )
    print(f"公网地址已写入 {tunnel_json_path}: {public_url}", flush=True)

    if _env_bool("FRP_ENABLED", default=True):
        _start_redirect_and_frp(tunnel_json_path)

    _start_two_stage_prefetch(port)

    if _env_bool("KEEP_ALIVE_HEARTBEAT", default=False):
        idle_limit_min = int(_env("IDLE_STOP_MINUTES", "45"))
        idle_since: float | None = None
        status_url = f"http://127.0.0.1:{port}/system/status"
        print(
            f"进入前台 60s 心跳保活模式（空闲自动停机阈值={idle_limit_min} 分钟，0 表示禁用）...",
            flush=True,
        )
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
                    f"[心跳 {time.strftime('%H:%M:%S')}] 忙碌 | running={q.get('running_feature')} "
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
                if idle_limit_min > 0 and idle_min >= idle_limit_min:
                    print(f"连续空闲满 {idle_limit_min} 分钟，准备退出并释放实例。", flush=True)
                    runtime.stop()
                    break


if __name__ == "__main__":
    main()
