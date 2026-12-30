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

Recipe = ImageRecipe | VideoRecipe
Resolution = str | tuple[int, int]

if sys.platform == "win32":
    from multiprocessing.connection import PipeConnection as Connection
else:
    from multiprocessing.connection import Connection

logger = logging.getLogger(__name__)


def _worker(channel: Connection, folder: Path, recipe: Recipe, resolution: Resolution) -> None:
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
                if isinstance(recipe, ImageRecipe):
                    assert isinstance(resolution, tuple)
                    case = NativeCase.from_image(recipe, *resolution)
                    report["prompt_mode"] = "cache"
                    output = folder / "output.png"
                else:
                    assert isinstance(resolution, str)
                    case = NativeCase.from_recipe(recipe, resolution)
                    output = folder / "output.mp4"
                with native_session(binary, folder / "models", case, report, progress) as engine:
                    count = 0
                    while True:
                        request = channel.recv()
                        if request is None:
                            return
                        prompt, seed, size, variation_seed, variation_strength = request
                        # 图像宽高通过 tela_render 的输入传递，不需要重新打开权重。
                        current = engine
                        if isinstance(size, tuple):
                            current = replace(
                                engine, case=replace(case, width=size[0], height=size[1])
                            )
                        metrics, media = current.generate(
                            prompt, seed, output, progress, variation_seed, variation_strength
                        )
                        metrics.update(
                            slerp_available="slerp_library" in report,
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

    def __init__(self, idle_s: int) -> None:
        self.idle_s = idle_s
        self.last_used = 0.0
        self.key: tuple[Recipe, str | None] | None = None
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

    def _start(self, recipe: Recipe, resolution: Resolution) -> None:
        ctx = mp.get_context("spawn")
        self._scratch = tempfile.TemporaryDirectory(prefix="h3-tela-")
        self._channel, child = ctx.Pipe()
        with child:
            process = ctx.Process(
                target=_worker,
                args=(child, Path(self._scratch.name), recipe, resolution),
                name="h3-tela",
                daemon=True,
            )
            process.start()
            self._process = process

    def generate(
        self,
        recipe: Recipe,
        resolution: Resolution,
        prompt: str,
        seed: int,
        output: Path,
        cancel: threading.Event,
        notify: Callable[[str, float | None], None],
        owner_id: str | None = None,
        variation_seed: int | None = None,
        variation_strength: int = 0,
    ) -> dict[str, Any]:
        start = time.monotonic()
        # 图片文本缓存只在同一用户的临时会话内复用，随引擎释放。
        image = isinstance(recipe, ImageRecipe)
        key = (recipe, owner_id if isinstance(resolution, tuple) else resolution)
        try:
            if not self.ready or self.key != key:
                self.close()
                notify("首次装载或切换 Tela 组合", None)
                self._start(recipe, resolution)
            else:
                notify("复用已装载的 Tela 引擎", None)
            channel = self._channel
            assert channel and self._scratch
            channel.send((prompt, seed, resolution, variation_seed, variation_strength))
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
