"""由 Notebook 内核直接加载。项目依赖和推理服务统一通过 uv 子进程运行。"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
UV_RUN = ["uv", "run", "--locked", "--extra", "colab"]
BENCHMARK_DIR = Path("/content/h3_benchmarks")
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
        # 每次启动都新建会话，仅结束本 Notebook 拥有的 uv 和子进程。
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=30)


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
        subprocess.run(["uv", "sync", "--locked", "--extra", "colab"], cwd=ROOT, check=True)
        subprocess.run([*UV_RUN, "python", "-m", "h3_combo.colab"], cwd=ROOT, check=True)

    def stop(self, *, keep_tunnel: bool = False) -> None:
        if self.server and self.server.poll() is None:
            url = f"http://127.0.0.1:{self.port}/system/status"
            with urllib.request.urlopen(url, timeout=5) as response:
                status = json.load(response)
            queue = status["queue"]
            if queue["running_feature"] or queue["total_queued"]:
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

    def open_tunnel(self, port: int, provider: str, token: str = "") -> str:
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
                    env={**os.environ, "NGROK_AUTHTOKEN": token} if provider == "ngrok" else None,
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

    def show_benchmark(
        self, port: int, *, auto_run: bool = False, keep_alive: bool = False, profile_name: str = ""
    ) -> None:
        if keep_alive and not auto_run:
            while True:
                print(f"保活心跳 {time.strftime('%H:%M:%S')}")
                time.sleep(60)

        profiles = json.loads(
            subprocess.check_output(
                [*UV_RUN, "python", "-m", "h3_combo.colab", "--profiles"],
                cwd=self.active_root(),
            )
        )
        selected = profile_name.strip() or profiles[0]
        if selected not in profiles:
            raise ValueError(f"未知测试方案 {selected}，可选 {profiles}")
        if auto_run:
            run_benchmark(port, selected, 2, runtime=self)
            return
        ui = importlib.import_module("IPython.display")
        widgets = importlib.import_module("ipywidgets")
        profile = widgets.Dropdown(options=profiles, value=selected, description="测试方案")
        runs = widgets.IntSlider(value=2, min=2, max=5, description="生成轮数")

        button = widgets.Button(description="开始 CUDA 实测", button_style="success")
        panel = widgets.Output()

        def on_start(_: Any) -> None:
            button.disabled = True
            try:
                with panel:
                    panel.clear_output()
                    run_benchmark(port, profile.value, runs.value, runtime=self)
            finally:
                button.disabled = False

        button.on_click(on_start)
        print("请保持服务空闲，首次测试会下载 Tela 权重并消耗 GPU 额度。")
        print(
            "推荐先选 tela-pih3（对比 π-H3 1.5 Video VAE vs DWD）"
            "或 tela-image（H3-Image vs Ideogram 4.6）。"
        )
        ui.display(profile, runs, button, panel)


def run_benchmark(
    port: int, profile: str, runs: int, *, runtime: ColabRuntime | None = None
) -> None:
    ui = importlib.import_module("IPython.display")

    output = BENCHMARK_DIR / datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    # 独立进程与服务使用同一解释器，避免 notebook 内核中已导入的模块影响成绩。
    env = os.environ.copy()
    if runtime and runtime.control:
        env["H3_BENCHMARK_CONTROL"] = runtime.control.name
    proc = subprocess.run(
        [
            *UV_RUN,
            "python",
            "-m",
            "h3_combo.benchmark",
            "--port",
            str(port),
            "--profile",
            profile,
            "--runs",
            str(runs),
            "--output",
            str(output),
        ],
        cwd=runtime.active_root() if runtime else ROOT,
        env=env,
        check=False,
    )
    report = next(output.glob("*/report.json"), None)
    if not report:
        raise RuntimeError(f"未生成测试报告，子进程退出码 {proc.returncode}，请检查日志。")
    result = json.loads(report.read_text(encoding="utf-8"))
    package = shutil.make_archive(str(output), "zip", report.parent)
    print("报告与成片", package)
    try:
        if "groups" in result:
            for group in result["groups"]:
                print(f"\n{group['case']} · {group['name']}")
                if not group["passed"]:
                    print("未通过", group.get("error", "未完成"))
                if "load_s" in group:
                    print("加载等待（秒）", group["load_s"])
                if "release_s" in group:
                    print("卸载收尾（秒）", group["release_s"])
                for row in group["results"]:
                    if "output" not in row:
                        continue
                    print(
                        f"第 {row['round']} 轮 · {row['metrics']['elapsed_s']} 秒",
                        row["metrics"]["stage_wall_s"],
                    )
                    if row["round"] == 1:
                        _preview(ui, report.parent / group["case"] / row["output"])
            for pair in result.get("paired", []):
                print(
                    f"{pair['base']} → {pair['case']} · {pair['option']} · "
                    f"热轮耗时减少 {pair['warm_time_saved_pct']}%"
                )
        else:
            _show_standard(ui, report, result)
    finally:
        importlib.import_module("google.colab.files").download(package)
    if proc.returncode or not result["passed"]:
        raise RuntimeError(result.get("error", "测试未通过"))
    print("测试通过。首轮可能包含模型初始化与编译，跨模型差异不能视作引擎提速。")


def _preview(ui: Any, path: Path) -> None:
    if path.suffix == ".mp4":
        ui.display(ui.Video(str(path), embed=True, width=560))
    else:
        ui.display(ui.Image(filename=str(path), width=480))


def _show_standard(ui: Any, report: Path, result: dict[str, Any]) -> None:
    if "load_s" in result:
        print(f"模型加载等待 {result['load_s']} 秒")
    for row in result["results"]:
        if "output" in row:
            path = report.parent / row["output"]
            metrics = row["metrics"]
            print(
                f"第 {row['round']} 轮 · 推理 {metrics['elapsed_s']} 秒 · "
                f"显存峰值 {metrics['peak_allocated_gib']} GiB · "
                f"缓存命中 {metrics['prompt_cache_hits']} · 相对首轮 {row['relative_to_first']} 倍"
            )
            print("各阶段耗时（秒）", metrics["stage_wall_s"])
            print("成片规格", row["media"])
            _preview(ui, path)
