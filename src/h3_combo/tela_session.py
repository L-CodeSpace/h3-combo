"""由单卡队列独占的 Tela 会话。原生 CUDA 只在可独立回收的子进程中运行。"""

from __future__ import annotations

import importlib
import logging
import multiprocessing as mp
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe
from h3_combo.pipelines.media_io import align_h3_num_frames

Recipe = ImageRecipe | VideoRecipe

if sys.platform == "win32":
    from multiprocessing.connection import PipeConnection as Connection
else:
    from multiprocessing.connection import Connection

logger = logging.getLogger(__name__)


def _worker(
    channel: Connection,
    folder: Path,
    recipe: Recipe,
    init_params: dict[str, Any],
) -> None:
    from h3_combo.tela_assets import prepare_runtime
    from h3_combo.tela_benchmark import NativeCase, native_session

    def progress(message: str, fraction: float | None = None) -> None:
        channel.send(("progress", message, fraction))

    with channel:
        try:
            root = Path.home() / ".cache/h3-combo/tela"
            root.mkdir(parents=True, exist_ok=True)
            lock = importlib.import_module("fcntl")
            with (root / "benchmark.lock").open("a") as handle:
                lock.flock(handle, lock.LOCK_EX | lock.LOCK_NB)
                progress("准备 Tela 运行环境")
                report: dict[str, Any] = {}
                binary = prepare_runtime(root, report, creation=True)
                steps_override: int | None = init_params.get("steps")
                hf_token: str | None = init_params.get("hf_token")
                if isinstance(recipe, ImageRecipe):
                    width = int(init_params.get("width", 1024))
                    height = int(init_params.get("height", 1024))
                    case = NativeCase.from_image(recipe, width, height, steps=steps_override)
                    report["prompt_mode"] = "cache"
                    output = folder / "output.png"
                else:
                    width = int(init_params.get("width", 1280))
                    height = int(init_params.get("height", 768))
                    duration_sec = float(init_params.get("duration_sec", 5.0))
                    generate_audio = bool(init_params.get("generate_audio", True))
                    case = NativeCase.from_recipe(
                        recipe,
                        (width, height),
                        duration_sec=duration_sec,
                        generate_audio=generate_audio,
                        steps=steps_override,
                    )
                    output = folder / "output.mp4"
                with native_session(
                    binary, folder / "models", case, report, progress, hf_token=hf_token
                ) as engine:
                    count = 0
                    while True:
                        request = channel.recv()
                        if request is None:
                            return
                        (
                            prompt,
                            seed,
                            size,
                            duration_sec,
                            variation_seed,
                            variation_strength,
                            ref_paths_raw,
                        ) = request
                        # 宽高与帧数直接通过 tela_inputs 传入，同组合无需重新装载权重。
                        req_w, req_h = size
                        next_case = replace(
                            case, width=req_w, height=req_h, duration_sec=duration_sec
                        )
                        next_frames = 1 if next_case.is_image else align_h3_num_frames(duration_sec)
                        current = replace(engine, case=next_case, frames=next_frames)
                        ref_paths = tuple(Path(p) for p in ref_paths_raw)
                        metrics, media = current.generate(
                            prompt,
                            seed,
                            output,
                            progress,
                            variation_seed,
                            variation_strength,
                            reference_paths=ref_paths,
                        )
                        metrics.update(
                            slerp_available=(
                                "slerp_library" in report and not next_case.is_ideogram
                            ),
                            media=media,
                            options=report["options"],
                            engine_reused=count > 0,
                            fetch_s=report["fetch_s"] if not count else 0.0,
                            load_s=report["load_s"] if not count else 0.0,
                            session_run=count + 1,
                        )
                        channel.send(("done", metrics, None))
                        count += 1
                        del prompt, request
        except (EOFError, BrokenPipeError):
            return
        except Exception as exc:
            error = re.sub(r"https?://\S+|hf_[a-zA-Z0-9]{20,}", "[已隐藏]", str(exc))
            channel.send(("error", f"{type(exc).__name__}: {error[:1500]}", None))


def _receive(
    channel: Connection,
    cancel: threading.Event,
    start: float,
    notify: Callable[[str, float | None], None],
) -> dict[str, Any]:
    while not cancel.is_set():
        if time.monotonic() - start > 7200:
            raise TimeoutError("Tela 任务超时")
        if not channel.poll(0.2):
            continue
        kind, result, fraction = channel.recv()
        if kind == "progress":
            notify(result, fraction)
            continue
        if kind == "error":
            raise RuntimeError(result)
        if kind != "done" or not isinstance(result, dict):
            raise RuntimeError("Tela 子进程返回无效结果")
        return result
    raise InterruptedError("Tela 任务已取消")


class TelaSession:
    """仅队列 worker 在执行中操作会话，空闲释放由队列锁保护。"""

    def __init__(self, idle_s: int, *, hf_token: str | None = None) -> None:
        self.idle_s = idle_s
        self.hf_token = hf_token
        self.last_used = 0.0
        self.key: tuple[Any, ...] | None = None
        self._process: mp.process.BaseProcess | None = None
        self._channel: Connection | None = None
        self._scratch: tempfile.TemporaryDirectory[str] | None = None

    @property
    def ready(self) -> bool:
        return self.key is not None and self._process is not None and self._process.is_alive()

    def expire(self) -> None:
        if self.key and (time.monotonic() - self.last_used >= self.idle_s or not self.ready):
            self.close()

    def close(self, *, abort: bool = False) -> None:
        process, channel = self._process, self._channel
        self.key = None
        if channel:
            if not abort:
                try:
                    channel.send(None)
                except (EOFError, OSError):
                    logger.warning("Tela 子进程已断开")
            channel.close()
            self._channel = None
        if process:
            if not abort:
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
            self._process = None
            logger.info("已释放 Tela 引擎")
        if self._scratch:
            self._scratch.cleanup()
            self._scratch = None

    def _start(self, recipe: Recipe, init_params: dict[str, Any]) -> None:
        ctx = mp.get_context("spawn")
        self._scratch = tempfile.TemporaryDirectory(prefix="h3-tela-")
        self._channel, child = ctx.Pipe()
        with child:
            process = ctx.Process(
                target=_worker,
                args=(child, Path(self._scratch.name), recipe, init_params),
                name="h3-tela",
                daemon=True,
            )
            process.start()
            self._process = process

    def generate(
        self,
        recipe: Recipe,
        size: tuple[int, int],
        prompt: str,
        seed: int,
        output: Path,
        cancel: threading.Event,
        notify: Callable[[str, float | None], None],
        *,
        owner_id: str | None = None,
        duration_sec: float = 5.0,
        generate_audio: bool = True,
        steps: int | None = None,
        variation_seed: int | None = None,
        variation_strength: int = 0,
        reference_paths: tuple[Path, ...] = (),
    ) -> dict[str, Any]:
        start = time.monotonic()
        image = isinstance(recipe, ImageRecipe)
        eff_steps = steps if steps is not None else recipe.steps
        # 图片文本缓存仅在同一用户会话内复用；视频侧当组合、步数、音频开关相同时可直接复用引擎。
        key: tuple[Any, ...] = (
            (recipe, eff_steps, owner_id) if image else (recipe, eff_steps, generate_audio)
        )
        init_params: dict[str, Any] = {
            "width": size[0],
            "height": size[1],
            "duration_sec": duration_sec,
            "generate_audio": generate_audio,
            "steps": eff_steps,
            "hf_token": self.hf_token,
        }
        try:
            if not self.ready or self.key != key:
                self.close()
                notify("首次装载或切换 Tela 引擎组合", None)
                self._start(recipe, init_params)
            else:
                notify("复用已驻留的 Tela 引擎", None)
            channel = self._channel
            assert channel and self._scratch
            channel.send(
                (
                    prompt,
                    seed,
                    size,
                    duration_sec,
                    variation_seed,
                    variation_strength,
                    tuple(str(p) for p in reference_paths),
                )
            )
            result = _receive(channel, cancel, start, notify)
            filename = "output.png" if image else "output.mp4"
            shutil.move(Path(self._scratch.name) / filename, output)
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            self.close(abort=True)
            raise RuntimeError("Tela 子进程异常退出，请检查 CUDA 日志") from exc
        except Exception:
            self.close(abort=True)
            raise
        else:
            self.key = key
            self.last_used = time.monotonic()
            result["total_s"] = round(self.last_used - start, 4)
            return result
