"""单卡队列独占的 Tela 会话：独立子进程托管 CUDA，同族支持 tela_set 原地热切换。"""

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
from pathlib import Path
from typing import Any, Literal

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe
from h3_combo.pipelines.media_io import DecodedReferenceVideo, decode_reference_video_for_tela

Recipe = ImageRecipe | VideoRecipe
RequestedAudioMode = Literal["auto", "generate", "forced", "none"]
ResolvedAudioMode = Literal["generate", "forced", "none"]

if sys.platform == "win32":
    from multiprocessing.connection import PipeConnection as Connection
else:
    from multiprocessing.connection import Connection

logger = logging.getLogger(__name__)


def _resolve_audio_mode(
    requested: RequestedAudioMode,
    *,
    generate_audio: bool,
    decoded_videos: tuple[DecodedReferenceVideo, ...],
) -> ResolvedAudioMode:
    """根据用户偏好与参考视频音轨状态，安全确定 Tela 原生 audio 选项。"""
    if requested == "none":
        return "none"
    if requested == "generate":
        return "generate"
    single_has_audio = len(decoded_videos) == 1 and bool(
        decoded_videos[0].audio_bytes and decoded_videos[0].audio_samples > 0
    )
    if requested == "forced":
        if single_has_audio:
            return "forced"
        return "generate" if generate_audio else "none"
    # requested == "auto"
    if single_has_audio:
        return "forced"
    return "generate" if generate_audio else "none"


def _build_case(
    recipe: Recipe,
    width: int,
    height: int,
    duration_sec: float,
    generate_audio: bool,
    steps: int | None,
    *,
    audio_mode: ResolvedAudioMode | None = None,
    first_frame_path: str | None = None,
    last_frame_path: str | None = None,
) -> Any:
    from h3_combo.tela_benchmark import NativeCase

    if isinstance(recipe, ImageRecipe):
        return NativeCase.from_image(recipe, width, height, steps=steps)
    return NativeCase.from_recipe(
        recipe,
        (width, height),
        duration_sec=duration_sec,
        generate_audio=generate_audio,
        audio_mode=audio_mode,
        first_frame_path=first_frame_path,
        last_frame_path=last_frame_path,
        steps=steps,
    )


def _worker(
    channel: Connection,
    folder: Path,
    recipe: Recipe,
    init_params: dict[str, Any],
) -> None:
    from h3_combo.tela_assets import prepare_runtime
    from h3_combo.tela_benchmark import native_session

    def progress(message: str, fraction: float | None = None) -> None:
        channel.send(("progress", message, fraction, None))

    def step_progress(message: str, fraction: float | None, step_num: int | None) -> None:
        channel.send(("progress", message, fraction, step_num))

    with channel:
        try:
            root = Path.home() / ".cache/h3-combo/tela"
            root.mkdir(parents=True, exist_ok=True)
            lock = importlib.import_module("fcntl")
            with (root / "benchmark.lock").open("a") as handle:
                lock.flock(handle, lock.LOCK_EX | lock.LOCK_NB)
                progress("准备 Tela 运行环境")
                report: dict[str, Any] = {
                    # 按 owner_id 隔离会话目录，安全启用文本编码缓存（不开启 preload-codecs，
                    # 避免 Colab 启动阶段预读 14 GiB 编解码器拖慢冷装载 2 倍以上）。
                    "prompt_mode": "cache",
                    "preload_codecs": False,
                }
                binary = prepare_runtime(root, report, creation=True)
                hf_token: str | None = init_params.get("hf_token")
                init_first = init_params.get("first_frame_path")
                init_last = init_params.get("last_frame_path")
                init_audio_mode: ResolvedAudioMode | None = init_params.get("init_audio_mode")
                init_case = _build_case(
                    recipe,
                    int(init_params.get("width", 1024)),
                    int(init_params.get("height", 1024)),
                    float(init_params.get("duration_sec", 5.0)),
                    bool(init_params.get("generate_audio", not isinstance(recipe, ImageRecipe))),
                    init_params.get("steps"),
                    audio_mode=init_audio_mode,
                    first_frame_path=str(init_first) if init_first else None,
                    last_frame_path=str(init_last) if init_last else None,
                )
                with native_session(
                    binary, folder / "models", init_case, report, progress, hf_token=hf_token
                ) as engine:
                    current = engine
                    count = 0
                    while True:
                        request = channel.recv()
                        if request is None:
                            return
                        (
                            req_recipe,
                            prompt,
                            seed,
                            size,
                            duration_sec,
                            generate_audio,
                            req_steps,
                            variation_seed,
                            variation_strength,
                            ref_paths_raw,
                            ref_video_paths_raw,
                            first_frame_raw,
                            last_frame_raw,
                            req_audio_mode,
                        ) = request
                        req_w, req_h = size
                        ref_video_paths = tuple(Path(p) for p in ref_video_paths_raw)
                        decoded_videos: tuple[DecodedReferenceVideo, ...] = ()
                        if ref_video_paths:
                            progress(f"正在解码 {len(ref_video_paths)} 段参考视频…")
                            decoded_videos = tuple(
                                decode_reference_video_for_tela(vp) for vp in ref_video_paths
                            )
                        resolved_audio = _resolve_audio_mode(
                            req_audio_mode,
                            generate_audio=generate_audio,
                            decoded_videos=decoded_videos,
                        )
                        next_case = _build_case(
                            req_recipe,
                            req_w,
                            req_h,
                            duration_sec,
                            generate_audio,
                            req_steps,
                            audio_mode=resolved_audio,
                            first_frame_path=first_frame_raw,
                            last_frame_path=last_frame_raw,
                        )
                        reconf_fetch_s = 0.0
                        reconfigure_s = 0.0
                        active_opts = list(report["options"])
                        if (
                            count > 0
                            or tuple(current.build_options(next_case)) != current.active_options
                        ):
                            current, active_opts, reconf_fetch_s, reconfigure_s = (
                                current.reconfigure(next_case, progress, hf_token=hf_token)
                            )
                        output = folder / ("output.png" if next_case.is_image else "output.mp4")
                        ref_paths = tuple(Path(p) for p in ref_paths_raw)
                        metrics, media = current.generate(
                            prompt,
                            seed,
                            output,
                            progress,
                            variation_seed,
                            variation_strength,
                            reference_paths=ref_paths,
                            decoded_videos=decoded_videos,
                            step_progress=step_progress,
                        )
                        metrics.update(
                            slerp_available=(
                                "slerp_library" in report and not next_case.is_ideogram
                            ),
                            media=media,
                            options=active_opts,
                            engine_reused=count > 0,
                            fetch_s=report["fetch_s"] if not count else reconf_fetch_s,
                            load_s=report["load_s"] if not count else reconfigure_s,
                            reconfigure_s=reconfigure_s,
                            session_run=count + 1,
                        )
                        channel.send(("done", metrics, None, None))
                        count += 1
                        del prompt, request
        except (EOFError, BrokenPipeError):
            return
        except Exception as exc:
            error = re.sub(r"https?://\S+|hf_[a-zA-Z0-9]{20,}", "[已隐藏]", str(exc))
            channel.send(("error", f"{type(exc).__name__}: {error[:1500]}", None, None))


def _receive(
    channel: Connection,
    cancel: threading.Event,
    start: float,
    notify: Callable[[str, float | None, int | None], None],
) -> dict[str, Any]:
    while not cancel.is_set():
        if time.monotonic() - start > 7200:
            raise TimeoutError("Tela 任务超时")
        if not channel.poll(0.2):
            continue
        packet = channel.recv()
        kind, result, fraction = packet[0], packet[1], packet[2]
        step_num = packet[3] if len(packet) > 3 else None
        if kind == "progress":
            notify(result, fraction, step_num)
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
        notify: Callable[[str, float | None, int | None], None],
        *,
        owner_id: str | None = None,
        duration_sec: float = 5.0,
        generate_audio: bool = True,
        steps: int | None = None,
        variation_seed: int | None = None,
        variation_strength: int = 0,
        reference_paths: tuple[Path, ...] = (),
        reference_video_paths: tuple[Path, ...] = (),
        first_frame_path: Path | None = None,
        last_frame_path: Path | None = None,
        audio_mode: RequestedAudioMode = "auto",
    ) -> dict[str, Any]:
        start = time.monotonic()
        image = isinstance(recipe, ImageRecipe)
        is_ideogram = isinstance(recipe, ImageRecipe) and recipe.model == "ideogram-4.6"
        relay_x2 = isinstance(recipe, VideoRecipe) and recipe.upscaler == "relayvsr-x2"
        eff_steps = steps if steps is not None else recipe.steps
        # 同模型家族（H3 家族共用 libtela-slerp.so，Ideogram 4.6 独立 libtela.so）
        # 且同用户会话内复用子进程，通过 tela_set 原地热切换参数（未变权重零重载）。
        key: tuple[Any, ...] = (is_ideogram, relay_x2, owner_id)
        init_audio_mode: ResolvedAudioMode = (
            "none"
            if image or audio_mode == "none" or (audio_mode == "auto" and not generate_audio)
            else "generate"
        )
        init_params: dict[str, Any] = {
            "width": size[0],
            "height": size[1],
            "duration_sec": duration_sec,
            "generate_audio": generate_audio,
            "init_audio_mode": init_audio_mode,
            "first_frame_path": str(first_frame_path) if first_frame_path else None,
            "last_frame_path": str(last_frame_path) if last_frame_path else None,
            "steps": eff_steps,
            "hf_token": self.hf_token,
        }
        try:
            if not self.ready or self.key != key:
                self.close()
                notify("首次装载或切换 Tela 引擎家族", None, 0)
                self._start(recipe, init_params)
            else:
                notify("复用已驻留的 Tela 引擎", None, 0)
            channel = self._channel
            assert channel and self._scratch
            channel.send(
                (
                    recipe,
                    prompt,
                    seed,
                    size,
                    duration_sec,
                    generate_audio,
                    eff_steps,
                    variation_seed,
                    variation_strength,
                    tuple(str(p) for p in reference_paths),
                    tuple(str(p) for p in reference_video_paths),
                    str(first_frame_path) if first_frame_path else None,
                    str(last_frame_path) if last_frame_path else None,
                    audio_mode,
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
