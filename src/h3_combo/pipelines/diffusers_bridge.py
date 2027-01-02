"""零 PyTorch 主进程与独立 Diffusers 子进程 Worker 的安全桥接层。

仅使用 Python 标准库（subprocess / json / threading），绝不导入 torch 或 diffusers。
在 Colab 环境下自动复用系统预装 CUDA PyTorch（/usr/bin/python3），并仅在首次调用时
按需将轻量 diffusers / sdnq 安装至隔离目录 <cache_dir>/diffusers_site（不污染主 .venv）。

支持轻量 4-bit 小模型（Qwen-Image-2.1-Turbo / FLUX 3 Image Klein）的 CPU 内存热停泊池：
- 两个小模型可在同一子进程的 CPU 内存中共存，切换仅需约 1.5~3.5 秒；
- 切向轻量 Tela W4A8 视频时可通过 park() 释放显存并保留 CPU 内存热停泊；
- 切向重型 Tela INT8 视频或空闲超时后直接 close()，由 OS 100% 回收 CUDA Context。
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
from typing import Any, cast

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe, is_diffusers_video_model
from h3_combo.model_registry import (
    DEFAULT_FLUX3_KLEIN_REPO as DEFAULT_FLUX3_KLEIN_REPO,
)
from h3_combo.model_registry import (
    DEFAULT_KREA2_REPO as DEFAULT_KREA2_REPO,
)
from h3_combo.model_registry import (
    DEFAULT_QWEN_IMAGE_21_REPO as DEFAULT_QWEN_IMAGE_21_REPO,
)
from h3_combo.model_registry import (
    DEFAULT_WAN22_I2V_REPO as DEFAULT_WAN22_I2V_REPO,
)
from h3_combo.model_registry import (
    DEFAULT_WAN22_LIGHTNING_REPO as DEFAULT_WAN22_LIGHTNING_REPO,
)
from h3_combo.model_registry import (
    DEFAULT_WAN22_T2V_REPO as DEFAULT_WAN22_T2V_REPO,
)
from h3_combo.model_registry import (
    DIFFUSERS_REGISTRY_ENTRIES,
)

DiffusersRecipe = ImageRecipe | VideoRecipe

logger = logging.getLogger(__name__)

_SDNQ_PROBE = (
    "import importlib.metadata, sdnq; "
    "parts = importlib.metadata.version('sdnq').split('.')[:3]; "
    "ver = tuple(int(x) for x in parts if x.isdigit()); "
    "assert ver >= (0, 3, 1), ver"
)

NotifyFn = (
    Callable[[str, float | None, int | None], None]
    | Callable[[str, float | None, int | None, str | None], None]
)


def _emit_notify(
    notify: NotifyFn,
    message: str,
    fraction: float | None,
    step: int | None,
    preview_data_url: str | None = None,
) -> None:
    if preview_data_url is not None:
        try:
            cast(Any, notify)(message, fraction, step, preview_data_url)
        except TypeError:
            cast(Any, notify)(message, fraction, step)
        return
    cast(Any, notify)(message, fraction, step)


@dataclass(frozen=True, slots=True)
class DiffusersModelSpec:
    model_id: str
    display_name: str
    default_repo_id: str
    pipeline_class: str
    estimated_vram_gib: float
    estimated_ram_gib: float
    default_recipe: DiffusersRecipe
    requires_sdnq: bool = True
    requires_peft: bool = False
    supports_references: bool = True
    max_references: int = 8
    ram_cacheable: bool = True


DIFFUSERS_MODEL_SPECS: dict[str, DiffusersModelSpec] = {
    entry.recipe.model: DiffusersModelSpec(
        model_id=entry.recipe.model,
        display_name=f"{entry.short_label} (4-bit)",
        default_repo_id=entry.hf_repo_id or "",
        pipeline_class=entry.pipeline_class or "DiffusionPipeline",
        estimated_vram_gib=entry.estimated_vram_gib,
        estimated_ram_gib=entry.estimated_ram_gib,
        default_recipe=entry.recipe,
        requires_sdnq=True,
        requires_peft=is_diffusers_video_model(entry.recipe.model),
        supports_references=entry.supports_references,
        max_references=entry.max_references,
        ram_cacheable=entry.ram_cacheable,
    )
    for entry in DIFFUSERS_REGISTRY_ENTRIES
}


@dataclass(frozen=True, slots=True)
class DiffusersParkedInfo:
    """驻留在 Diffusers 子进程 CPU 内存池中的热停泊轻量模型快照。"""

    model_id: str
    recipe: DiffusersRecipe
    est_ram_gib: float


def default_worker_script() -> Path:
    """定位位于仓库根目录下 workers/diffusers_worker.py 的独立执行脚本。"""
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
    """管理按需拉起、支持小模型 CPU 内存热停泊池与随时彻底释放的 Diffusers 子进程会话。"""

    def __init__(
        self,
        *,
        cache_dir: Path,
        hf_token: str | None = None,
        python_executable: str = "",
        idle_s: int = 600,
        parked_idle_s: int | None = None,
        cancel_grace_s: float = 6.0,
        auto_install: bool = True,
        qwen_image_21_repo: str = "",
        flux3_klein_repo: str = "",
        krea2_repo: str = "",
        wan22_t2v_repo: str = "",
        wan22_i2v_repo: str = "",
        wan22_lightning_repo: str = "",
        worker_script: Path | None = None,
    ) -> None:
        self._cache_dir = cache_dir
        self._hf_token = hf_token
        self._configured_python = python_executable.strip()
        self._idle_s = max(0, int(idle_s))
        self._parked_idle_s = (
            max(0, int(parked_idle_s))
            if parked_idle_s is not None
            else (max(self._idle_s * 3, 1800) if self._idle_s > 0 else 0)
        )
        self._cancel_grace_s = max(0.2, float(cancel_grace_s))
        self._auto_install = bool(auto_install)
        self._repo_overrides: dict[str, str] = {}
        if qwen_image_21_repo.strip():
            self._repo_overrides["qwen-image-2.1-turbo"] = qwen_image_21_repo.strip()
        if flux3_klein_repo.strip():
            self._repo_overrides["flux-3-klein"] = flux3_klein_repo.strip()
        if krea2_repo.strip():
            self._repo_overrides["krea-2-turbo"] = krea2_repo.strip()
        if wan22_t2v_repo.strip():
            self._repo_overrides["wan2.2-t2v-a14b"] = wan22_t2v_repo.strip()
        if wan22_i2v_repo.strip():
            self._repo_overrides["wan2.2-i2v-a14b"] = wan22_i2v_repo.strip()
        self._wan22_lightning_repo = wan22_lightning_repo.strip() or DEFAULT_WAN22_LIGHTNING_REPO
        self._worker_script = worker_script or default_worker_script()

        # self._lock 仅保护微秒级内存字段读写，绝不在持锁状态下做 I/O、等待或调用回调！
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._event_queue: std_queue.Queue[dict[str, Any] | None] = std_queue.Queue()
        self._active_recipe: DiffusersRecipe | None = None
        self._active_model: str | None = None
        self._active_in_vram: bool = False
        self._parked_models: dict[str, DiffusersRecipe] = {}
        self._model_loaded: bool = False
        self._last_used: float = 0.0
        self._resolved_python: str | None = None
        self._bootstrapped_models: set[str] = set()
        self._kernels_checked: bool = False

    @property
    def site_dir(self) -> Path:
        return self._cache_dir / "diffusers_site"

    @property
    def ready(self) -> bool:
        """子进程存活且至少有一个活跃或热停泊模型（或刚拉起待用）。"""
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def active_in_vram(self) -> bool:
        """当前是否有 Diffusers 模型驻留在 CUDA 显存中（热停泊在 CPU 内存时为 False）。"""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return False
            return self._active_in_vram and self._active_recipe is not None

    @property
    def parked(self) -> bool:
        """子进程存活、当前无显存驻留模型，但 CPU 内存池中仍有热停泊小模型。"""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return False
            return (not self._active_in_vram) and bool(self._parked_models)

    @property
    def active_recipe(self) -> DiffusersRecipe | None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            return self._active_recipe if self._active_in_vram else None

    @property
    def active_model(self) -> str | None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            return self._active_model if self._active_in_vram else None

    def list_parked_models(self) -> list[DiffusersParkedInfo]:
        """返回当前热停泊在 Diffusers 子进程 CPU 内存池中的轻量模型列表。"""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return []
            items: list[DiffusersParkedInfo] = []
            for mid, rec in self._parked_models.items():
                spec = DIFFUSERS_MODEL_SPECS.get(mid)
                items.append(
                    DiffusersParkedInfo(
                        model_id=mid,
                        recipe=rec,
                        est_ram_gib=spec.estimated_ram_gib if spec is not None else 8.0,
                    )
                )
            return items

    def is_model_parked(self, model_id: str) -> bool:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return False
            return model_id in self._parked_models

    def can_park_active(self) -> bool:
        """当前处于显存的 Diffusers 模型是否支持移回 CPU RAM 热停泊（轻量 4-bit 小模型）。"""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return False
            if not self._active_in_vram or self._active_model is None:
                return bool(self._parked_models)
            spec = DIFFUSERS_MODEL_SPECS.get(self._active_model)
            return bool(spec and spec.ram_cacheable)

    @property
    def idle_remaining_s(self) -> float | None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            window = self._idle_s if self._active_in_vram else self._parked_idle_s
            if window <= 0:
                return 0.0
            elapsed = max(0.0, time.monotonic() - self._last_used)
            return round(max(0.0, window - elapsed), 1)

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
        # 持久化 Triton 与 TorchInductor 编译缓存，避免重启或热更新后首图重编译卡顿 70~130s
        triton_dir = self._cache_dir / "triton_cache"
        inductor_dir = self._cache_dir / "torchinductor_cache"
        triton_dir.mkdir(parents=True, exist_ok=True)
        inductor_dir.mkdir(parents=True, exist_ok=True)
        env.setdefault("TRITON_CACHE_DIR", str(triton_dir))
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_dir))
        # 默认关闭 SDNQ Triton/TorchInductor 现场编译，消除首次及切换分辨率时 115~165s 编译卡顿；
        # 若显式开启 H3_DIFFUSERS_TRITON_MM=1 则允许 SDNQ 启用 torch.compile 加速同尺寸连抽。
        triton_mm_flag = env.get("H3_DIFFUSERS_TRITON_MM", "").strip().lower()
        if triton_mm_flag not in ("1", "true", "yes", "on"):
            env.setdefault("SDNQ_USE_TORCH_COMPILE", "0")
        sage_flag = env.get("H3_DIFFUSERS_SAGEATTN", "").strip().lower()
        if sage_flag not in ("0", "false", "no", "off"):
            env.setdefault("DIFFUSERS_TRUST_REMOTE_KERNELS", "true")
        if self._hf_token and not env.get("HF_TOKEN"):
            env["HF_TOKEN"] = self._hf_token
        return env

    def _ensure_optional_kernels(
        self,
        python_exe: str,
        env: dict[str, str],
        notify: NotifyFn,
    ) -> None:
        """非阻断引导轻量 kernels>=0.12，供 Diffusers 拉取预编译 SageAttention 2 CUDA 内核。"""
        if self._kernels_checked or not self._auto_install:
            return
        self._kernels_checked = True
        sage_flag = env.get("H3_DIFFUSERS_SAGEATTN", "").strip().lower()
        if sage_flag in ("0", "false", "no", "off"):
            return
        probe_code = (
            "import importlib.metadata, kernels; "
            "v = tuple(int(p) for p in importlib.metadata.version('kernels').split('.')[:2] "
            "if p.isdigit()); assert v >= (0, 12), v"
        )
        if (
            subprocess.run(
                [python_exe, "-c", probe_code],
                env=env,
                capture_output=True,
                timeout=15,
                check=False,
            ).returncode
            == 0
        ):
            return
        uv_bin = shutil.which("uv")
        if not uv_bin:
            return
        self.site_dir.mkdir(parents=True, exist_ok=True)
        _emit_notify(notify, "正在安装预编译注意力内核加载器（kernels>=0.12）…", 0.03, 0)
        inst = subprocess.run(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                python_exe,
                "--target",
                str(self.site_dir),
                "--no-deps",
                "--upgrade",
                "kernels>=0.12",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if inst.returncode == 0:
            logger.info("已在隔离目录就绪 kernels>=0.12（支持预编译 SageAttention 2）")
        else:
            logger.warning(
                "安装可选加速依赖 kernels 失败（将自动回退原生 Flash SDPA）：%s",
                (inst.stderr or inst.stdout).strip()[-240:],
            )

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
        self._ensure_optional_kernels(python_exe, env, notify)

        check_parts = [f"from diffusers import {spec.pipeline_class}"]
        if spec.requires_sdnq:
            check_parts.append(_SDNQ_PROBE)
        if spec.requires_peft:
            check_parts.append("import peft, ftfy")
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

        if spec.requires_sdnq:
            sdnq_ok = (
                subprocess.run(
                    [python_exe, "-c", _SDNQ_PROBE],
                    env=env,
                    capture_output=True,
                    timeout=20,
                    check=False,
                ).returncode
                == 0
            )
            if not sdnq_ok:
                pkgs_to_install.append("sdnq>=0.3.1")

        extra_mods: list[tuple[str, str]] = [
            ("accelerate", "accelerate"),
            ("transformers", "transformers>=4.49.0"),
            ("safetensors", "safetensors"),
            ("sentencepiece", "sentencepiece"),
            ("google.protobuf", "protobuf"),
        ]
        if spec.requires_peft:
            extra_mods.extend([("peft", "peft"), ("ftfy", "ftfy")])

        for mod_name, pkg_name in extra_mods:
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
            _emit_notify(
                notify,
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
                "--upgrade",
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
        self._active_in_vram = False
        self._parked_models.clear()
        self._model_loaded = False
        return proc

    def _sync_parked_models_locked(
        self,
        parked_keys: Any,
        *,
        recipe_hint: DiffusersRecipe | None = None,
    ) -> None:
        if not isinstance(parked_keys, list):
            return
        updated: dict[str, DiffusersRecipe] = {}
        for raw_id in parked_keys:
            mid = str(raw_id)
            if mid in self._parked_models:
                updated[mid] = self._parked_models[mid]
            elif recipe_hint is not None and recipe_hint.model == mid:
                updated[mid] = recipe_hint
            elif mid in DIFFUSERS_MODEL_SPECS:
                updated[mid] = DIFFUSERS_MODEL_SPECS[mid].default_recipe
        self._parked_models = updated

    def close(self) -> float:
        """立即结束 Diffusers 子进程，由操作系统 100% 回收 CUDA Context 与显存。"""
        with self._lock:
            proc = self._detach_locked()
        return _terminate_proc(proc)

    def park(self) -> tuple[bool, float]:
        """将当前轻量 Diffusers 模型移回 CPU RAM 热停泊（不退出进程）；若不支持则回退 close。"""
        with self._lock:
            proc = self._proc
            eq = self._event_queue
            if proc is None or proc.poll() is not None:
                self._detach_locked()
                return False, 0.0
            active_id = self._active_model
            active_rec = self._active_recipe
            in_vram = self._active_in_vram
            has_parked = bool(self._parked_models)

        if not in_vram:
            return has_parked, 0.0

        spec = DIFFUSERS_MODEL_SPECS.get(active_id) if active_id else None
        if spec is None or not spec.ram_cacheable:
            unload_s = self.close()
            return False, unload_s

        assert proc.stdin is not None
        try:
            proc.stdin.write(json.dumps({"cmd": "park"}) + "\n")
            proc.stdin.flush()
            msg = eq.get(timeout=30.0)
        except (OSError, std_queue.Empty):
            unload_s = self.close()
            return False, unload_s

        if not isinstance(msg, dict) or msg.get("event") != "parked":
            unload_s = self.close()
            return False, unload_s

        parked_ok = bool(msg.get("parked", False))
        unload_s = float(msg.get("unload_s") or 0.0)
        with self._lock:
            self._active_in_vram = False
            self._active_recipe = None
            self._active_model = None
            self._last_used = time.monotonic()
            self._sync_parked_models_locked(msg.get("parked_models"), recipe_hint=active_rec)
        return parked_ok, round(unload_s, 3)

    def warm_park(
        self,
        recipe: DiffusersRecipe,
        cancel: threading.Event,
        notify: NotifyFn,
    ) -> dict[str, Any]:
        """空闲时将指定轻量 Diffusers 模型预载入 CPU 内存热停泊池（不占用显存）。"""
        if cancel.is_set():
            raise InterruptedError("预载已取消")
        model_id = recipe.model
        spec = DIFFUSERS_MODEL_SPECS.get(model_id)
        if spec is None or not spec.ram_cacheable:
            raise ValueError(f"{recipe.label} 不支持 Diffusers CPU 内存热停泊预载。")

        repo_id = self.resolve_repo_id(model_id)
        python_exe = self.resolve_python()
        self._ensure_dependencies(python_exe, model_id, notify)

        with self._lock:
            proc = self._proc if (self._proc is not None and self._proc.poll() is None) else None
            eq = self._event_queue if proc is not None else None

        if proc is None or eq is None:
            _emit_notify(notify, f"正在拉起隔离 PyTorch 内存池（{spec.display_name}）…", 0.06, 0)
            new_proc, new_eq, reader_thread, stderr_thread = self._spawn_worker(python_exe)
            if cancel.is_set():
                _terminate_proc(new_proc)
                raise InterruptedError("预载已取消")
            with self._lock:
                self._proc = new_proc
                self._event_queue = new_eq
                self._reader_thread = reader_thread
                self._stderr_thread = stderr_thread
                self._last_used = time.monotonic()
            proc = new_proc
            eq = new_eq

        assert proc.stdin is not None
        try:
            proc.stdin.write(
                json.dumps(
                    {"cmd": "warm_park", "model": model_id, "repo_id": repo_id},
                    ensure_ascii=False,
                )
                + "\n"
            )
            proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise RuntimeError(f"发送内存预载请求失败：{exc}") from exc

        while True:
            if cancel.is_set():
                self.close()
                raise InterruptedError("预载已取消")
            try:
                msg = eq.get(timeout=0.2)
            except std_queue.Empty:
                if proc.poll() is not None:
                    code = proc.returncode
                    self.close()
                    raise RuntimeError(f"Diffusers 子进程预载异常退出（code={code}）") from None
                continue
            if msg is None:
                self.close()
                raise RuntimeError("Diffusers 子进程连接断开。")
            ev = msg.get("event")
            if ev == "progress":
                _emit_notify(
                    notify,
                    str(msg.get("message") or "正在预载入内存…"),
                    float(msg["fraction"]) if msg.get("fraction") is not None else None,
                    0,
                )
            elif ev == "warm_parked":
                result = dict(msg.get("result") or {})
                with self._lock:
                    self._last_used = time.monotonic()
                    self._sync_parked_models_locked(result.get("parked_models"), recipe_hint=recipe)
                return result
            elif ev == "error":
                raise RuntimeError(str(msg.get("error") or "Diffusers 内存预载失败"))

    def evict(self, model_id: str) -> tuple[bool, float]:
        """从 Diffusers CPU 内存池中手动释放指定热停泊模型。"""
        with self._lock:
            proc = self._proc
            eq = self._event_queue
            if proc is None or proc.poll() is not None or model_id not in self._parked_models:
                return False, 0.0

        assert proc.stdin is not None
        try:
            proc.stdin.write(json.dumps({"cmd": "evict", "model": model_id}) + "\n")
            proc.stdin.flush()
            msg = eq.get(timeout=15.0)
        except (OSError, std_queue.Empty):
            return False, self.close()

        if not isinstance(msg, dict) or msg.get("event") != "evicted":
            return False, 0.0

        evicted = bool(msg.get("evicted", False))
        unload_s = float(msg.get("unload_s") or 0.0)
        close_empty = False
        with self._lock:
            self._sync_parked_models_locked(msg.get("parked_models"))
            if not self._active_in_vram and not self._parked_models:
                close_empty = True
        if close_empty:
            unload_s += self.close()
        return evicted, round(unload_s, 3)

    def expire(self) -> bool:
        """两阶段空闲回收：满 idle_s 先热停泊至内存释放显存；停泊满 parked_idle_s 再退出进程。"""
        action: str = "none"
        proc_to_stop: subprocess.Popen[str] | None = None
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._detach_locked()
                return False
            if self._idle_s <= 0:
                return False
            elapsed = time.monotonic() - self._last_used
            if self._active_in_vram:
                if elapsed >= self._idle_s:
                    spec = (
                        DIFFUSERS_MODEL_SPECS.get(self._active_model)
                        if self._active_model
                        else None
                    )
                    if spec is not None and spec.ram_cacheable:
                        action = "park"
                    else:
                        logger.info(
                            "Diffusers 子进程空闲超过 %ss，自动关闭以归还显存与内存。",
                            self._idle_s,
                        )
                        proc_to_stop = self._detach_locked()
                        action = "close"
            elif self._parked_idle_s > 0 and elapsed >= self._parked_idle_s:
                logger.info(
                    "Diffusers 热停泊池空闲超过 %ss，自动关闭以归还主机内存。",
                    self._parked_idle_s,
                )
                proc_to_stop = self._detach_locked()
                action = "close"
        if action == "park":
            logger.info(
                "Diffusers 显存空闲超过 %ss，自动热停泊至主机内存（保留 2~5s 秒切）。",
                self._idle_s,
            )
            parked_ok, _ = self.park()
            if not parked_ok:
                self.close()
            return True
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
        reference_paths: tuple[Path, ...] = (),
        native_rgba: bool = False,
    ) -> dict[str, Any]:
        """调用隔离 Diffusers 子进程生成/编辑单张 PNG，支持小模型内存热切换与随时强杀取消。"""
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
        req: dict[str, Any] = {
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
        if reference_paths:
            req["reference_paths"] = [str(p) for p in reference_paths]
        if native_rgba:
            req["native_rgba"] = True
        return self._run_generation_cmd(
            recipe=recipe,
            model_id=model_id,
            req=req,
            output=output,
            cancel=cancel,
            notify=notify,
        )

    def generate_video(
        self,
        recipe: VideoRecipe,
        size: tuple[int, int],
        prompt: str,
        seed: int,
        output: Path,
        cancel: threading.Event,
        notify: NotifyFn,
        *,
        duration_sec: float = 5.0,
        steps: int | None = None,
        variation_seed: int | None = None,
        variation_strength: int = 0,
        first_frame_path: Path | None = None,
        last_frame_path: Path | None = None,
        negative_prompt: str = "",
        guidance_scale: float | None = None,
        guidance_scale_2: float | None = None,
    ) -> dict[str, Any]:
        """调用隔离 Diffusers 子进程生成 Wan 2.2 A14B 视频（最保守独占释放 + 步边界热取消）。"""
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
        req: dict[str, Any] = {
            "cmd": "generate_video",
            "model": model_id,
            "repo_id": repo_id,
            "lightning_repo": self._wan22_lightning_repo,
            "sampler": recipe.sampler,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": int(size[0]),
            "height": int(size[1]),
            "duration_sec": float(duration_sec),
            "steps": eff_steps,
            "seed": eff_seed,
            "output": str(output),
        }
        if guidance_scale is not None:
            req["guidance_scale"] = float(guidance_scale)
        if guidance_scale_2 is not None:
            req["guidance_scale_2"] = float(guidance_scale_2)
        if first_frame_path is not None:
            req["first_frame_path"] = str(first_frame_path)
        if last_frame_path is not None:
            req["last_frame_path"] = str(last_frame_path)
        return self._run_generation_cmd(
            recipe=recipe,
            model_id=model_id,
            req=req,
            output=output,
            cancel=cancel,
            notify=notify,
        )

    def _run_generation_cmd(
        self,
        *,
        recipe: DiffusersRecipe,
        model_id: str,
        req: dict[str, Any],
        output: Path,
        cancel: threading.Event,
        notify: NotifyFn,
    ) -> dict[str, Any]:
        spec = DIFFUSERS_MODEL_SPECS[model_id]
        python_exe = self.resolve_python()
        self._ensure_dependencies(python_exe, model_id, notify)

        # 仅在微秒级状态交换期间持锁；绝不在持锁状态下调用 notify()、等待子进程或终止进程！
        old_proc: subprocess.Popen[str] | None = None
        proc: subprocess.Popen[str] | None = None
        eq: std_queue.Queue[dict[str, Any] | None] | None = None
        prev_active_recipe: DiffusersRecipe | None = None
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            cur_spec = DIFFUSERS_MODEL_SPECS.get(self._active_model) if self._active_model else None
            # 同模型复用，或两个均为可内存缓存的小模型（Qwen-Image 2.1 <-> FLUX 3 Klein），
            # 或子进程仅处于小模型热停泊池态 -> 直接复用同一子进程！
            # Wan 2.2 (ram_cacheable=False) 切向任何其他模型或从其他模型切入均独占重建进程防 OOM。
            can_reuse_proc = alive and (
                self._active_model == model_id
                or (spec.ram_cacheable and (cur_spec is None or cur_spec.ram_cacheable))
            )
            if can_reuse_proc:
                proc = self._proc
                eq = self._event_queue
                prev_active_recipe = self._active_recipe
                self._active_recipe = recipe
                self._active_model = model_id
                self._active_in_vram = True
                self._parked_models.pop(model_id, None)
                self._last_used = time.monotonic()
            else:
                old_proc = self._detach_locked()

        if old_proc is not None:
            _terminate_proc(old_proc)

        if proc is None or eq is None:
            _emit_notify(
                notify,
                f"正在拉起隔离 PyTorch 子进程（{spec.display_name}）…",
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
                self._active_in_vram = True
                self._last_used = time.monotonic()
            proc = new_proc
            eq = new_eq

        assert proc.stdin is not None
        try:
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise RuntimeError(f"向 Diffusers 子进程写入请求失败：{exc}") from exc

        cancel_sent = False
        cancel_deadline = 0.0
        while True:
            if cancel.is_set() and not cancel_sent:
                cancel_sent = True
                cancel_deadline = time.monotonic() + self._cancel_grace_s
                _emit_notify(
                    notify,
                    "正在步边界安全取消（保留显存模型免重载）…",
                    None,
                    None,
                )
                try:
                    proc.stdin.write(json.dumps({"cmd": "cancel"}) + "\n")
                    proc.stdin.flush()
                except OSError:
                    self.close()
                    raise InterruptedError("任务已取消") from None

            if cancel_sent and time.monotonic() >= cancel_deadline:
                logger.warning(
                    "Diffusers 热取消在 %.1fs 内未响应，回退强杀子进程。",
                    self._cancel_grace_s,
                )
                self.close()
                raise InterruptedError("任务已取消")

            try:
                msg = eq.get(timeout=0.15)
            except std_queue.Empty:
                if proc.poll() is not None:
                    exit_code = proc.returncode
                    self.close()
                    if cancel_sent:
                        raise InterruptedError("任务已取消") from None
                    raise RuntimeError(f"Diffusers 子进程异常退出（code={exit_code}）") from None
                continue

            if msg is None:
                self.close()
                if cancel_sent:
                    raise InterruptedError("任务已取消") from None
                raise RuntimeError("Diffusers 子进程连接意外断开。")

            event = msg.get("event")
            if event == "cancelled":
                with self._lock:
                    self._last_used = time.monotonic()
                    if "parked_models" in msg:
                        self._sync_parked_models_locked(
                            msg.get("parked_models"),
                            recipe_hint=prev_active_recipe,
                        )
                raise InterruptedError("任务已取消")
            if event == "progress":
                if cancel_sent:
                    continue
                raw_preview = msg.get("preview_data_url")
                preview_url = (
                    raw_preview
                    if isinstance(raw_preview, str) and raw_preview.startswith("data:image/")
                    else None
                )
                _emit_notify(
                    notify,
                    str(msg.get("message") or "正在推理…"),
                    float(msg["fraction"]) if msg.get("fraction") is not None else None,
                    int(msg["step"]) if msg.get("step") is not None else None,
                    preview_url,
                )
            elif event == "done":
                metrics = msg.get("metrics")
                with self._lock:
                    self._model_loaded = True
                    self._active_in_vram = True
                    self._last_used = time.monotonic()
                    if isinstance(metrics, dict) and "parked_models" in metrics:
                        self._sync_parked_models_locked(
                            metrics.get("parked_models"),
                            recipe_hint=prev_active_recipe,
                        )
                if cancel_sent:
                    with contextlib.suppress(OSError):
                        if output.is_file():
                            output.unlink()
                    raise InterruptedError("任务已取消")
                return (
                    dict(metrics)
                    if isinstance(metrics, dict)
                    else {"engine": "diffusers_subprocess"}
                )
            elif event == "error":
                err_text = str(msg.get("error") or "Diffusers 推理失败")
                if cancel_sent:
                    self.close()
                    raise InterruptedError("任务已取消")
                if (
                    not self._model_loaded
                    or "out of memory" in err_text.lower()
                    or "cuda" in err_text.lower()
                ):
                    self.close()
                raise RuntimeError(err_text)
