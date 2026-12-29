"""在项目环境中维持可选的外部代理，Colab 内置代理由 Notebook 内核处理。"""

from __future__ import annotations

import argparse
import atexit
import importlib
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def _cloudflare(port: int) -> str:
    binary = Path("/usr/local/bin/cloudflared")
    log_path = Path("/content/cloudflared_h3.log")
    if not binary.exists():
        url = (
            "https://github.com/cloudflare/cloudflared/releases/latest/download/"
            "cloudflared-linux-amd64"
        )
        urllib.request.urlretrieve(url, binary)
        os.chmod(binary, 0o755)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [binary, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    # 未拿到链接或 Notebook 关闭管道时，不留下脱离代理入口的子进程。
    atexit.register(proc.terminate)
    for _ in range(30):
        time.sleep(1)
        if proc.poll() is not None:
            break
        match = re.search(
            r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
            log_path.read_text(encoding="utf-8", errors="replace"),
        )
        if match:
            return match.group(0)
    raise RuntimeError(f"未能在 30 秒内获取 Cloudflare Tunnel 链接，请查看 {log_path}")


def open_tunnel(port: int, provider: str) -> str:
    if provider == "cloudflare":
        return _cloudflare(port)
    if provider == "gradio":
        networking = importlib.import_module("gradio.networking")
        return str(
            networking.setup_tunnel(
                local_host="127.0.0.1",
                local_port=port,
                share_token=secrets.token_urlsafe(32),
                share_server_address=None,
                share_server_tls_certificate=None,
            )
        )
    if provider == "ngrok":
        ngrok = importlib.import_module("pyngrok.ngrok")
        token = os.environ.pop("NGROK_AUTHTOKEN", "").strip()
        if token:
            ngrok.set_auth_token(token)
        return str(ngrok.connect(port, bind_tls=True).public_url)
    raise ValueError(f"不支持的反向代理类型 {provider}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=("cloudflare", "gradio", "ngrok"))
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    print("H3_TUNNEL_URL=" + open_tunnel(args.port, args.provider), flush=True)
    # Gradio 和 ngrok 的客户端会随所属 Python 进程退出。
    sys.stdin.readline()
