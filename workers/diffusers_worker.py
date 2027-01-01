#!/usr/bin/env python3
"""独立隔离的 PyTorch / Diffusers 生图子进程 Worker（NDJSON over stdio）。

本脚本位于 src/h3_combo/ 之外，由主服务按需拉起（默认复用 Colab 系统预装 CUDA PyTorch），
与零 PyTorch 主进程完全隔离；子进程退出时操作系统 100% 回收 CUDA Context 与显存碎片。
"""

from __future__ import annotations

import gc
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# 将 Python stdout 与底层 fd 1 均定向到 stderr，确保独立协议通道严格只输出单行 JSON 帧，
# 避免 C++/CUDA/HuggingFace 扩展直接写入 fd 1 污染 NDJSON 协议。
try:
    _PROTO_FD = os.dup(1)
    os.dup2(2, 1)
    _PROTO_OUT = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1)
except OSError:
    _PROTO_OUT = sys.stdout
sys.stdout = sys.stderr


def _emit(payload: dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


class _WorkerState:
    def __init__(self) -> None:
        self.model_key: str | None = None
        self.repo_id: str | None = None
        self.pipe: Any = None
        self.offloaded: bool = False
        self.session_run: int = 0

    def unload(self) -> None:
        if self.pipe is not None:
            self.pipe = None
            self.model_key = None
            self.repo_id = None
            self.offloaded = False
            self.session_run = 0
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass

    def ensure_loaded(
        self,
        model_key: str,
        repo_id: str,
        *,
        total_steps: int,
    ) -> float:
        if self.pipe is not None and self.model_key == model_key and self.repo_id == repo_id:
            return 0.0

        self.unload()
        t0 = time.perf_counter()

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Diffusers 子进程未检测到可用 CUDA GPU。")

        # 读取可用显存与算力，自动决定全模驻留显存或启用模型级 CPU Offload。
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_gib = free_bytes / (1024**3)
        total_gib = total_bytes / (1024**3)
        major, minor = torch.cuda.get_device_capability()
        sm_version = major * 10 + minor

        label = "Z-Image Turbo" if model_key == "z-image-turbo" else "Krea-2 Turbo (FP8)"
        _emit(
            {
                "event": "progress",
                "step": 0,
                "total_steps": total_steps,
                "fraction": 0.08,
                "message": (
                    f"正在载入 {label}（{repo_id} · 可用显存 {free_gib:.1f}/{total_gib:.1f} GiB）…"
                ),
            }
        )

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
        }
        if token:
            load_kwargs["token"] = token

        if model_key == "z-image-turbo":
            from diffusers import ZImagePipeline

            pipe = ZImagePipeline.from_pretrained(repo_id, **load_kwargs)
            use_offload = free_gib < 17.5
        elif model_key == "krea-2-turbo":
            from diffusers import Krea2Pipeline

            pipe = Krea2Pipeline.from_pretrained(repo_id, **load_kwargs)
            is_fp8_repo = "fp8" in repo_id.lower()
            # L4 (SM89) 上 TorchAO FP8 W8A8 全模 ~17.7 GiB 可直接入显存满速跑；
            # 若显存余量不足或使用未量化 BF16 仓库，则自动开启 model CPU offload 防 OOM。
            use_offload = (not is_fp8_repo) or (free_gib < 19.2) or (sm_version < 89)
        else:
            raise ValueError(f"不支持的 Diffusers 模型: {model_key}")

        if use_offload:
            _emit(
                {
                    "event": "progress",
                    "step": 0,
                    "total_steps": total_steps,
                    "fraction": 0.16,
                    "message": f"正在启用 CPU Offload 装配 {label}…",
                }
            )
            pipe.enable_model_cpu_offload()
        else:
            _emit(
                {
                    "event": "progress",
                    "step": 0,
                    "total_steps": total_steps,
                    "fraction": 0.16,
                    "message": f"正在将 {label} 移入 CUDA 显存…",
                }
            )
            pipe.to("cuda")

        self.pipe = pipe
        self.model_key = model_key
        self.repo_id = repo_id
        self.offloaded = use_offload
        self.session_run = 0
        return round(time.perf_counter() - t0, 3)

    def generate(self, req: dict[str, Any]) -> dict[str, Any]:
        import torch

        model_key = str(req["model"])
        repo_id = str(req["repo_id"])
        prompt = str(req["prompt"])
        width = int(req.get("width", 1024))
        height = int(req.get("height", 1024))
        steps = int(req.get("steps", 9 if model_key == "z-image-turbo" else 8))
        seed = int(req.get("seed", 42))
        output_path = Path(str(req["output"]))

        load_s = self.ensure_loaded(model_key, repo_id, total_steps=steps)
        self.session_run += 1

        # 大图自动开启 VAE tiling 防解码峰值 OOM
        if (width * height) > 1_250_000:
            vae_tiling_fn = getattr(self.pipe, "enable_vae_tiling", None)
            if callable(vae_tiling_fn):
                vae_tiling_fn()
            elif hasattr(self.pipe, "vae") and hasattr(self.pipe.vae, "enable_tiling"):
                self.pipe.vae.enable_tiling()

        label = "Z-Image Turbo" if model_key == "z-image-turbo" else "Krea-2 Turbo"
        _emit(
            {
                "event": "progress",
                "step": 0,
                "total_steps": steps,
                "fraction": 0.2,
                "message": f"{label} 开始去噪（{width}×{height} · {steps} 步）…",
            }
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        gen_device = "cpu" if self.offloaded else "cuda"
        generator = torch.Generator(device=gen_device).manual_seed(seed & 0xFFFFFFFFFFFFFFFF)

        t_infer = time.perf_counter()

        def _on_step_end(
            _pipeline: Any,
            step_index: int,
            _timestep: Any,
            callback_kwargs: dict[str, Any],
        ) -> dict[str, Any]:
            done_step = min(steps, step_index + 1)
            frac = 0.2 + 0.72 * (done_step / max(steps, 1))
            _emit(
                {
                    "event": "progress",
                    "step": done_step,
                    "total_steps": steps,
                    "fraction": round(frac, 4),
                    "message": f"{label} 去噪第 {done_step}/{steps} 步（{width}×{height}）",
                }
            )
            return callback_kwargs

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "generator": generator,
        }
        try:
            call_params = inspect.signature(self.pipe.__call__).parameters
        except (TypeError, ValueError):
            call_params = {}
        if not call_params or "guidance_scale" in call_params:
            call_kwargs["guidance_scale"] = 0.0
        if not call_params or "callback_on_step_end" in call_params:
            call_kwargs["callback_on_step_end"] = _on_step_end
        if not call_params or "callback_on_step_end_tensor_inputs" in call_params:
            call_kwargs["callback_on_step_end_tensor_inputs"] = []

        with torch.inference_mode():
            result = self.pipe(**call_kwargs)

        images = getattr(result, "images", None)
        if not images:
            raise RuntimeError("Diffusers 推理未返回图像结果。")

        _emit(
            {
                "event": "progress",
                "step": steps,
                "total_steps": steps,
                "fraction": 0.95,
                "message": "正在编码并保存 PNG 图像…",
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        images[0].save(output_path, format="PNG")
        elapsed_s = round(time.perf_counter() - t_infer, 3)

        vram_peak_gb = 0.0
        if torch.cuda.is_available():
            vram_peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

        return {
            "engine": "diffusers_subprocess",
            "model": model_key,
            "repo_id": repo_id,
            "load_s": load_s,
            "elapsed_s": elapsed_s,
            "total_s": round(load_s + elapsed_s, 3),
            "fetch_s": 0.0,
            "session_run": self.session_run,
            "steps": steps,
            "offloaded": self.offloaded,
            "vram_peak_gb": vram_peak_gb,
            "stage_wall_s": {"load": load_s, "infer": elapsed_s},
            "diagnostics": [
                f"diffusers_subprocess:{model_key}",
                f"repo={repo_id}",
                f"offload={'on' if self.offloaded else 'off'}",
                f"vram_peak={vram_peak_gb}GB",
            ],
        }


def main() -> None:
    state = _WorkerState()
    _emit({"event": "ready", "pid": os.getpid()})
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as exc:
            _emit({"event": "error", "error": f"InvalidJSON: {exc}"})
            continue
        cmd = msg.get("cmd")
        if cmd == "ping":
            _emit(
                {
                    "event": "pong",
                    "loaded_model": state.model_key,
                    "repo_id": state.repo_id,
                }
            )
        elif cmd == "shutdown":
            state.unload()
            _emit({"event": "bye"})
            break
        elif cmd == "generate":
            try:
                metrics = state.generate(msg)
                _emit({"event": "done", "metrics": metrics})
            except Exception as exc:
                tb = traceback.format_exc(limit=4)
                sys.stderr.write(tb + "\n")
                sys.stderr.flush()
                _emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        else:
            _emit({"event": "error", "error": f"UnknownCommand: {cmd}"})


if __name__ == "__main__":
    main()
