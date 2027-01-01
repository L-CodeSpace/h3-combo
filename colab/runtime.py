"""由 Notebook 内核直接加载。项目依赖和推理服务统一通过 uv 子进程运行。"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
UV_RUN = ["uv", "run", "--locked", "--extra", "colab"]
TUNNEL_LOG = Path("/content/h3_combo_tunnel.log")
TUNNEL_URL_JSON = Path("/content/tunnel_url.json")


def _write_tunnel_state(
    path: Path,
    *,
    public_url: str,
    provider: str = "",
    port: int = 0,
) -> bool:
    """原子写入 /content/tunnel_url.json，供外部 FRP 302 重定向服务读取最新公网入口。"""
    if not path.parent.exists():
        return False
    payload = {
        "public_url": public_url.strip().rstrip("/"),
        "provider": provider,
        "port": int(port),
        "updated_at": datetime.now(UTC).isoformat(),
    }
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
    except OSError:
        return False
    else:
        return True
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _stop(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is not None and proc.poll() is None:
        # 每次启动都新建会话，仅结束本 Notebook 拥有的 uv 和子进程；超时则升级 SIGKILL 强杀。
        with contextlib.suppress(ProcessLookupError, OSError):
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, OSError):
                if hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5)


def _run_logged(cmd: list[str], *, cwd: Path, echo_on_success: bool = False) -> None:
    """在 Notebook 单元格中可见地输出子进程错误或检查摘要（避免 stderr 被吞掉）。"""
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc is None:
        return
    out = (proc.stdout or "").strip()
    if proc.returncode != 0:
        if out:
            print(out[-4000:])
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=out)
    if echo_on_success and out:
        print(out)


class ColabRuntime:
    server_log = Path("/content/h3_combo_server.log")

    def __init__(
        self,
        source: tempfile.TemporaryDirectory[str] | None = None,
        *,
        tunnel_url_path: Path = TUNNEL_URL_JSON,
    ) -> None:
        # 保持本次解压目录有效，uv 的虚拟环境不能在同步后搬迁。
        self.source = source
        self.server: subprocess.Popen[bytes] | None = None
        self.tunnel: subprocess.Popen[bytes] | None = None
        self.tunnel_port = 0
        self.public_url = ""
        self.tunnel_url_path = tunnel_url_path
        self.port = 0
        self.control: tempfile.TemporaryDirectory[str] | None = None

    def active_root(self) -> Path:
        if self.control is None:
            return ROOT
        return (Path(self.control.name) / "active").resolve(strict=True)

    def prepare(self) -> None:
        _run_logged(["uv", "sync", "--locked", "--extra", "colab"], cwd=ROOT)
        _run_logged(
            [*UV_RUN, "python", "-m", "h3_combo.colab"],
            cwd=ROOT,
            echo_on_success=True,
        )

    def stop(self, *, keep_tunnel: bool = False) -> None:
        if self.server and self.server.poll() is None:
            url = f"http://127.0.0.1:{self.port}/system/status"
            status: dict[str, Any] | None = None
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    parsed = json.load(response)
                    if isinstance(parsed, dict):
                        status = parsed
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                # 旧服务挂起或不可达时绝不阻断重跑 Cell 2/3，直接清理旧进程以便自动恢复。
                print(f"旧服务无响应（{type(exc).__name__}），将强制终止并清理旧进程…")
            if status is not None:
                queue = status.get("queue")
                if isinstance(queue, dict) and (
                    queue.get("running_feature") or queue.get("total_queued")
                ):
                    raise RuntimeError("服务正在处理任务，请等待空闲后再更新或重启。")
        if not keep_tunnel:
            had_tunnel = self.tunnel is not None or bool(self.public_url)
            _stop(self.tunnel)
            self.tunnel = None
            self.tunnel_port = 0
            self.public_url = ""
            if had_tunnel and self.tunnel_url_path.exists():
                _write_tunnel_state(self.tunnel_url_path, public_url="")
        _stop(self.server)
        self.server = None
        if self.control:
            self.control.cleanup()
            self.control = None

    def start(self, env: dict[str, str]) -> subprocess.Popen[bytes]:
        next_port = int(env["H3_PORT"])
        preserve_tunnel = (
            self.tunnel is not None and self.tunnel.poll() is None and self.tunnel_port == next_port
        )
        self.stop(keep_tunnel=preserve_tunnel)
        self.port = next_port
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError(f"端口 {self.port} 已被占用，请检查已有服务。")
        self.control = tempfile.TemporaryDirectory(prefix="h3-control-", dir=ROOT.parent)
        with self.server_log.open("w", encoding="utf-8") as log:
            self.server = subprocess.Popen(
                [str(ROOT / ".venv/bin/python"), "-m", "h3_combo.colab_gateway"],
                cwd=ROOT,
                env={**env, "H3_CONTROL_DIR": self.control.name},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        if preserve_tunnel and self.public_url:
            print(f"已保活现有公网隧道（端口 {self.port}）：{self.public_url}")
        return self.server

    def wait_ready(self) -> None:
        assert self.server is not None
        url = f"http://127.0.0.1:{self.port}/system/status"
        for _ in range(90):
            time.sleep(1)
            if self.server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    data = json.load(response)
            except OSError:
                continue
            print("H3-Combo 服务已就绪！")
            print(json.dumps(data["hardware"], indent=2, ensure_ascii=False))
            return
        _stop(self.server)
        print(self.server_log.read_text(encoding="utf-8", errors="replace")[-2000:])
        raise RuntimeError(f"服务启动失败或超时，请检查 {self.server_log}")

    def open_tunnel(self, port: int, provider: str, *_legacy_args: Any) -> str:
        ui = importlib.import_module("IPython.display")
        _stop(self.tunnel)
        if provider == "colab_proxy":
            output = importlib.import_module("google.colab.output")
            url = output.eval_js(f"google.colab.kernel.proxyPort({port})")
        else:
            with TUNNEL_LOG.open("w", encoding="utf-8") as log:
                self.tunnel = subprocess.Popen(
                    [*UV_RUN, "python", "-m", "h3_combo.colab_tunnel", provider, str(port)],
                    cwd=ROOT,
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            url = None
            for _ in range(90):
                time.sleep(1)
                if self.tunnel.poll() is not None:
                    break
                for line in TUNNEL_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("H3_TUNNEL_URL="):
                        url = line.removeprefix("H3_TUNNEL_URL=")
                        break
                if url:
                    break
            if not url:
                _stop(self.tunnel)
                raise RuntimeError(f"未能获取 {provider} 入口，请查看 {TUNNEL_LOG}")

        base = str(url).rstrip("/")
        self.tunnel_port = int(port)
        self.public_url = base
        if _write_tunnel_state(
            self.tunnel_url_path,
            public_url=base,
            provider=provider,
            port=port,
        ):
            print(f"公网地址已同步写入 {self.tunnel_url_path}")
        print(f"H3-Combo · {provider} · {base}")
        entries = {
            "创作台": "/",
            "Swagger UI": "/docs",
            "ReDoc": "/redoc",
            "OpenAPI": "/openapi.json",
        }
        links = [
            f'<a target="_blank" href="{base}{path}">{name}</a>' for name, path in entries.items()
        ]
        ui.display(ui.HTML(" &nbsp; · &nbsp; ".join(links)))
        return base
