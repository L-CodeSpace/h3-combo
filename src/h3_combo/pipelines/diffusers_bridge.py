"""零 PyTorch 主进程与独立 Diffusers 子进程 Worker 的安全桥接层。

仅使用 Python 标准库（subprocess / json / threading），绝不导入 torch 或 diffusers。
在 Colab 环境下自动复用系统预装 CUDA PyTorch（/usr/bin/python3），并仅在首次调用时
按需将轻量 diffusers / torchao 安装至隔离目录 <cache_dir>/diffusers_site（不污染主 .venv）。
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue as std_queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from h3_combo.benchmark_recipes import ImageRecipe

logger = logging.getLogger(__name__)

DEFAULT_Z_IMAGE_REPO = "Tongyi-MAI/Z-Image-Turbo"
DEFAULT_KREA2_REPO = "kavi-labs/Krea-2-Turbo-Diffusers-FP8"

NotifyFn = Callable[[str, float | None, int | None], None]


@dataclass(frozen=True, slots=True)
class DiffusersModelSpec:
    model_id: str
    display_name: str
    default_repo_id: str
    pipeline_class: str
    estimated_vram_gib: float
    estimated_ram_gib: float
    requires_torchao: bool = False


DIFFUSERS_MODEL_SPECS: dict[str, DiffusersModelSpec] = {
    "z-image-turbo": DiffusersModelSpec(
        model_id="z-image-turbo",
        display_name="Z-Image Turbo",
        default_repo_id=DEFAULT_Z_IMAGE_REPO,
        pipeline_class="ZImagePipeline",
        estimated_vram_gib=16.5,
        estimated_ram_gib=18.0,
        requires_torchao=False,
    ),
    "krea-2-turbo": DiffusersModelSpec(
        model_id="krea-2-turbo",
        display_name="Krea-2 Turbo (FP8)",
        default_repo_id=DEFAULT_KREA2_REPO,
        pipeline_class="Krea2Pipeline",
        estimated_vram_gib=18.5,
        estimated_ram_gib=20.0,
        requires_torchao=True,
    ),
}


def default_worker_script() -> Path:
    """定位位于仓库根目录下 workers/diffusers_worker.py 的独立执行脚本。"""
    # src/h3_combo/pipelines/diffusers_bridge.py -> repo root = parents[3]
    repo_root = Path(__file__).resolve().parents[3]
    candidate = repo_root / "workers" / "diffusers_worker.py"
    if candidate.is_file():
        return candidate
    cwd_candidate = Path.cwd() / "workers" / "diffusers_worker.py"
    if cwd_candidate.is_file():
        return cwd_candidate
    return candidate


def _terminate_proc(proc: subprocess.Popen[str] | None) -> float:
    """无锁安全终止 Diffusers 子进程，由操作系统 100% 回收 CUDA Context 与显存。"""
    if proc is None:
        return 0.0
    t0 = time.perf_counter()
    if proc.poll() is None:
        with contextlib.suppress(OSError, ValueError):
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=3.0)
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()
    return round(time.perf_counter() - t0, 3)


def _probe_python_cuda_torch(python_exe: str, timeout: float = 15.0) -> tuple[bool, str]:
    """探测目标 Python 解释器是否具备可用 PyTorch（优先 CUDA）。"""
    try:
        proc = subprocess.run(
            [
                python_exe,
                "-c",
                "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()[:200]
    mode = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "unknown"
    return True, mode


class DiffusersSubprocessSession:
    """管理单个按需拉起、闲置/切换即杀的 Diffusers 子进程会话。"""

    def __init__(
        self,
        *,
        cache_dir: Path,
        hf_token: str | None = None,
        python_executable: str = "",
        idle_s: int = 180,
        auto_install: bool = True,
        z_image_repo: str = "",
        krea2_repo: str = "",
        worker_script: Path | None = None,
    ) -> None:
        self._cache_dir = cache_dir
        self._hf_token = hf_token
        self._configured_python = python_executable.strip()
        self._idle_s = max(0, int(idle_s))
        self._auto_install = bool(auto_install)
        self._repo_overrides: dict[str, str] = {}
        if z_image_repo.strip():
            self._repo_overrides["z-image-turbo"] = z_image_repo.strip()
        if krea2_repo.strip():
            self._repo_overrides["krea-2-turbo"] = krea2_repo.strip()
        self._worker_script = worker_script or default_worker_script()

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._event_queue: std_queue.Queue[dict[str, Any] | None] = std_queue.Queue()
        self._active_recipe: ImageRecipe | None = None
        self._active_model: str | None = None
        self._last_used: float = 0.0
        self._resolved_python: str | None = None
        self._bootstrapped_models: set[str] = set()

    @property
    def site_dir(self) -> Path:
        return self._cache_dir / "diffusers_site"

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def active_recipe(self) -> ImageRecipe | None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            return self._active_recipe

    @property
    def active_model(self) -> str | None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            return self._active_model

    @property
    def idle_remaining_s(self) -> float | None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            if self._idle_s <= 0:
                return 0.0
            elapsed = max(0.0, time.monotonic() - self._last_used)
            return round(max(0.0, self._idle_s - elapsed), 1)

    def resolve_repo_id(self, model_id: str) -> str:
        spec = DIFFUSERS_MODEL_SPECS.get(model_id)
        if spec is None:
            raise ValueError(f"未知的 Diffusers 模型: {model_id}")
        return self._repo_overrides.get(model_id, spec.default_repo_id)

    def resolve_python(self) -> str:
        """定位安装了 CUDA PyTorch 的外部 Python 解释器（不污染 H3-Combo 主 .venv）。"""
        if self._resolved_python:
            return self._resolved_python
        if self._configured_python:
            self._resolved_python = self._configured_python
            return self._resolved_python

        candidates: list[str] = []
        if sys.platform != "win32" and Path("/usr/bin/python3").is_file():
            candidates.append("/usr/bin/python3")
        for name in ("python3", "python"):
            found = shutil.which(name)
            if found and found not in candidates:
                candidates.append(found)

        fallback_cpu: str | None = None
        for exe in candidates:
            # 跳过当前无 PyTorch 的主 .venv 解释器，优先选系统 CUDA PyTorch
            if Path(exe).resolve() == Path(sys.executable).resolve():
                continue
            ok, mode = _probe_python_cuda_torch(exe)
            if ok and mode == "cuda":
                self._resolved_python = exe
                return exe
            if ok and fallback_cpu is None:
                fallback_cpu = exe

        if fallback_cpu:
            self._resolved_python = fallback_cpu
            return fallback_cpu

        raise RuntimeError(
            "未检测到带 PyTorch 的外部 Python 解释器（Colab 默认应存在 /usr/bin/python3）；"
            "如需在本地使用，请设置环境变量 H3_DIFFUSERS_PYTHON 指向已安装 CUDA PyTorch 的 Python。"
        )

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        site = str(self.site_dir)
        existing_py = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{site}{os.pathsep}{existing_py}" if existing_py else site
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        if self._hf_token and not env.get("HF_TOKEN"):
            env["HF_TOKEN"] = self._hf_token
        return env

    def _ensure_dependencies(
        self,
        python_exe: str,
        model_id: str,
        notify: NotifyFn,
    ) -> None:
        if model_id in self._bootstrapped_models:
            return
        spec = DIFFUSERS_MODEL_SPECS[model_id]
        env = self._build_env()

        check_parts = [f"from diffusers import {spec.pipeline_class}"]
        if spec.requires_torchao:
            check_parts.append("import torchao")
        check_parts.append("import accelerate, transformers, safetensors")
        probe_code = "; ".join(check_parts)

        probe = subprocess.run(
            [python_exe, "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if probe.returncode == 0:
            self._bootstrapped_models.add(model_id)
            return

        if not self._auto_install:
            err_tail = (probe.stderr or probe.stdout).strip()[:280]
            raise RuntimeError(
                f"Diffusers 子进程缺少 {spec.pipeline_class} 或量化依赖"
                f"（已禁用自动安装）：{err_tail}"
            )

        self.site_dir.mkdir(parents=True, exist_ok=True)
        uv_bin = shutil.which("uv")
        if not uv_bin:
            raise RuntimeError("未找到 uv 命令，无法自动引导隔离的 diffusers_site 依赖。")

        # 逐项检测缺失的轻量包，使用 --no-deps 安装到独立 diffusers_site，
        # 绝不重复下载 2.5GB torch，也不污染主 .venv 或系统 site-packages。
        pkgs_to_install: list[str] = []
        diffusers_ok = (
            subprocess.run(
                [python_exe, "-c", f"from diffusers import {spec.pipeline_class}"],
                env=env,
                capture_output=True,
                timeout=20,
                check=False,
            ).returncode
            == 0
        )
        if not diffusers_ok:
            pkgs_to_install.append("git+https://github.com/huggingface/diffusers.git")

        if spec.requires_torchao:
            ao_ok = (
                subprocess.run(
                    [python_exe, "-c", "import torchao"],
                    env=env,
                    capture_output=True,
                    timeout=20,
                    check=False,
                ).returncode
                == 0
            )
            if not ao_ok:
                pkgs_to_install.append("torchao")

        for mod_name, pkg_name in (
            ("accelerate", "accelerate"),
            ("transformers", "transformers>=4.49.0"),
            ("safetensors", "safetensors"),
            ("sentencepiece", "sentencepiece"),
            ("google.protobuf", "protobuf"),
        ):
            mod_ok = (
                subprocess.run(
                    [python_exe, "-c", f"import {mod_name}"],
                    env=env,
                    capture_output=True,
                    timeout=15,
                    check=False,
                ).returncode
                == 0
            )
            if not mod_ok:
                pkgs_to_install.append(pkg_name)

        if pkgs_to_install:
            notify(
                f"首次启用 {spec.display_name}：正在隔离目录安装轻量依赖"
                f"（{', '.join(pkgs_to_install)}）…",
                0.04,
                0,
            )
            logger.info("引导 Diffusers 隔离依赖至 %s: %s", self.site_dir, pkgs_to_install)
            install_cmd = [
                uv_bin,
                "pip",
                "install",
                "--python",
                python_exe,
                "--target",
                str(self.site_dir),
                "--no-deps",
                *pkgs_to_install,
            ]
            inst = subprocess.run(
                install_cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if inst.returncode != 0:
                tail = (inst.stderr or inst.stdout).strip()[-500:]
                raise RuntimeError(f"安装 Diffusers 隔离依赖失败：{tail}")

        verify = subprocess.run(
            [python_exe, "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if verify.returncode != 0:
            tail = (verify.stderr or verify.stdout).strip()[-400:]
            raise RuntimeError(f"Diffusers 依赖引导后校验失败：{tail}")
        self._bootstrapped_models.add(model_id)

    def _spawn_worker(
        self, python_exe: str
    ) -> tuple[
        subprocess.Popen[str],
        std_queue.Queue[dict[str, Any] | None],
        threading.Thread,
        threading.Thread,
    ]:
        """无锁拉起隔离 Diffusers 子进程并等待 ready 握手（避免阻塞队列/状态轮询锁）。"""
        if not self._worker_script.is_file():
            raise RuntimeError(f"缺少 Diffusers Worker 脚本：{self._worker_script}")

        eq: std_queue.Queue[dict[str, Any] | None] = std_queue.Queue()
        proc = subprocess.Popen(
            [python_exe, str(self._worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=self._build_env(),
        )

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for raw in proc.stdout:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        eq.put(json.loads(line))
                    except json.JSONDecodeError:
                        logger.debug("Diffusers worker 非 JSON 输出: %s", line[:200])
            finally:
                eq.put(None)

        def _read_stderr() -> None:
            assert proc.stderr is not None
            for raw in proc.stderr:
                line = raw.rstrip()
                if line:
                    logger.info("[diffusers-worker] %s", line[:300])

        reader_thread = threading.Thread(target=_read_stdout, name="diffusers-stdout", daemon=True)
        stderr_thread = threading.Thread(target=_read_stderr, name="diffusers-stderr", daemon=True)
        reader_thread.start()
        stderr_thread.start()

        try:
            first = eq.get(timeout=45.0)
        except std_queue.Empty as exc:
            _terminate_proc(proc)
            raise RuntimeError("Diffusers 子进程启动超时。") from exc
        if first is None or first.get("event") != "ready":
            _terminate_proc(proc)
            raise RuntimeError(f"Diffusers 子进程启动失败：{first}")
        return proc, eq, reader_thread, stderr_thread

    def _detach_locked(self) -> subprocess.Popen[str] | None:
        proc = self._proc
        self._proc = None
        self._active_recipe = None
        self._active_model = None
        return proc

    def close(self) -> float:
        """立即结束 Diffusers 子进程，由操作系统 100% 回收 CUDA Context 与显存。"""
        with self._lock:
            proc = self._detach_locked()
        return _terminate_proc(proc)

    def expire(self) -> bool:
        """空闲超时后自动关闭子进程，归还显存与主机内存。"""
        proc_to_stop: subprocess.Popen[str] | None = None
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._detach_locked()
                return False
            if self._idle_s <= 0:
                return False
            if (time.monotonic() - self._last_used) >= self._idle_s:
                logger.info("Diffusers 子进程空闲超过 %ss，自动关闭以归还显存。", self._idle_s)
                proc_to_stop = self._detach_locked()
        if proc_to_stop is not None:
            _terminate_proc(proc_to_stop)
            return True
        return False

    def generate(
        self,
        recipe: ImageRecipe,
        size: tuple[int, int],
        prompt: str,
        seed: int,
        output: Path,
        cancel: threading.Event,
        notify: NotifyFn,
        *,
        steps: int | None = None,
        variation_seed: int | None = None,
        variation_strength: int = 0,
    ) -> dict[str, Any]:
        """调用隔离 Diffusers 子进程生成单张 PNG，支持实时步进进度与随时强杀取消。"""
        if cancel.is_set():
            raise InterruptedError("任务已取消")

        model_id = recipe.model
        repo_id = self.resolve_repo_id(model_id)
        eff_steps = int(steps if steps is not None else recipe.steps)
        eff_seed = (
            int(variation_seed)
            if variation_strength > 0 and variation_seed is not None
            else int(seed)
        )

        python_exe = self.resolve_python()
        self._ensure_dependencies(python_exe, model_id, notify)

        # 仅在微秒级状态交换期间持锁；绝不在持锁状态下调用 notify()、等待子进程或终止进程，
        # 彻底杜绝与 VramPriorityJobQueue._lock 之间的 AB-BA 死锁及状态轮询阻塞。
        old_proc: subprocess.Popen[str] | None = None
        proc: subprocess.Popen[str] | None = None
        eq: std_queue.Queue[dict[str, Any] | None] | None = None
        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._active_model == model_id
            ):
                proc = self._proc
                eq = self._event_queue
                self._active_recipe = recipe
                self._last_used = time.monotonic()
            else:
                old_proc = self._detach_locked()

        if old_proc is not None:
            _terminate_proc(old_proc)

        if proc is None or eq is None:
            notify(
                f"正在拉起隔离 PyTorch 子进程（{DIFFUSERS_MODEL_SPECS[model_id].display_name}）…",
                0.05,
                0,
            )
            new_proc, new_eq, reader_thread, stderr_thread = self._spawn_worker(python_exe)
            if cancel.is_set():
                _terminate_proc(new_proc)
                raise InterruptedError("任务已取消")
            with self._lock:
                self._proc = new_proc
                self._event_queue = new_eq
                self._reader_thread = reader_thread
                self._stderr_thread = stderr_thread
                self._active_recipe = recipe
                self._active_model = model_id
                self._last_used = time.monotonic()
            proc = new_proc
            eq = new_eq

        assert proc.stdin is not None
        req = {
            "cmd": "generate",
            "model": model_id,
            "repo_id": repo_id,
            "prompt": prompt,
            "width": int(size[0]),
            "height": int(size[1]),
            "steps": eff_steps,
            "seed": eff_seed,
            "output": str(output),
        }
        try:
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise RuntimeError(f"向 Diffusers 子进程写入请求失败：{exc}") from exc

        # 循环读取子进程进度帧，同时响应用户取消信号
        while True:
            if cancel.is_set():
                self.close()
                raise InterruptedError("任务已取消")
            try:
                msg = eq.get(timeout=0.15)
            except std_queue.Empty:
                if proc.poll() is not None:
                    exit_code = proc.returncode
                    self.close()
                    raise RuntimeError(f"Diffusers 子进程异常退出（code={exit_code}）") from None
                continue

            if msg is None:
                self.close()
                raise RuntimeError("Diffusers 子进程连接意外断开。")

            event = msg.get("event")
            if event == "progress":
                notify(
                    str(msg.get("message") or "正在推理…"),
                    float(msg["fraction"]) if msg.get("fraction") is not None else None,
                    int(msg["step"]) if msg.get("step") is not None else None,
                )
            elif event == "done":
                with self._lock:
                    self._last_used = time.monotonic()
                metrics = msg.get("metrics")
                return (
                    dict(metrics)
                    if isinstance(metrics, dict)
                    else {"engine": "diffusers_subprocess"}
                )
            elif event == "error":
                err_text = str(msg.get("error") or "Diffusers 推理失败")
                # 发生 CUDA OOM 等严重错误时顺手重启子进程释放坏状态
                if "out of memory" in err_text.lower() or "cuda" in err_text.lower():
                    self.close()
                raise RuntimeError(err_text)
