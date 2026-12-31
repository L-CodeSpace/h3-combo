"""单卡队列独占的 Tela 会话：持久编码缓存、tela_free_vram 热停泊、tela_set 热切换与诊断。"""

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
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from h3_combo.benchmark_recipes import ImageRecipe, VideoRecipe
from h3_combo.pipelines.media_io import (
    DecodedReferenceAudio,
    DecodedReferenceVideo,
    decode_reference_audio_for_tela,
    decode_reference_video_for_tela,
)
from h3_combo.tela_native import TelaCancelledError

Recipe = ImageRecipe | VideoRecipe
RequestedAudioMode = Literal["auto", "generate", "forced", "none"]
ResolvedAudioMode = Literal["generate", "forced", "none"]
SessionNotify = Callable[[str, float | None, int | None, str | None], None]


class _HotCancelledError(InterruptedError):
    """子进程已通过原生 tela_cancel 优雅中止当前任务，常驻显存权重与进程保持完好。"""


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
    decoded_audios: tuple[DecodedReferenceAudio, ...] = (),
) -> ResolvedAudioMode:
    """根据用户偏好、参考视频与独立参考音频状态，安全确定 Tela 原生 audio 选项。"""
    if requested == "none":
        return "none"
    if requested == "generate":
        return "generate"
    single_vid_audio = (
        len(decoded_videos) == 1
        and len(decoded_audios) == 0
        and bool(decoded_videos[0].audio_bytes and decoded_videos[0].audio_samples > 0)
    )
    single_standalone_audio = (
        len(decoded_videos) == 0
        and len(decoded_audios) == 1
        and bool(decoded_audios[0].pcm_bytes and decoded_audios[0].samples > 0)
    )
    if requested == "forced":
        if single_vid_audio or single_standalone_audio:
            return "forced"
        return "generate" if generate_audio else "none"
    # requested == "auto": 单段含声参考视频默认保留原声；附带独立参考音频默认重配音色生成
    if single_vid_audio:
        return "forced"
    return "generate" if generate_audio else "none"


def _diagnose_timings(
    metrics: dict[str, Any],
    *,
    engine_reused: bool,
    resumed_from_park: bool,
    reconfigure_s: float,
    load_s: float,
    checkpoint_changed: bool = False,
) -> list[str]:
    """根据实测分段耗时与缓存状态生成诊断标签，便于发现配置漂移或慢盘回退。"""
    notes: list[str] = []
    stages = metrics.get("stage_wall_s") or {}
    encode_s = float(stages.get("encode") or 0.0)
    restore_s = float(stages.get("restore") or 0.0)
    if metrics.get("cache_hit"):
        notes.append("prompt_cache_hit")
    elif 0.0 < encode_s < 0.2:
        metrics["cache_hit"] = True
        metrics["disk_cache_hit"] = True
        notes.append("prompt_disk_cache_hit")
    elif encode_s >= 15.0:
        notes.append("cold_text_encoder_read")
    if resumed_from_park:
        notes.append(f"resumed_from_ram_park({restore_s:.2f}s)")
    elif not engine_reused and load_s >= 25.0:
        notes.append("cold_disk_dit_load")
    if engine_reused and reconfigure_s >= 25.0:
        notes.append(
            "checkpoint_switch_reload" if checkpoint_changed else "full_dit_reload_or_fold"
        )
    elif engine_reused and 0.0 < reconfigure_s < 10.0:
        notes.append("fast_hot_reconfigure")
    return notes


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

    # 创作会话默认启用 preview=on，每步去噪实时流式推送低清草图（Benchmark 仍保持 preview=off）
    if isinstance(recipe, ImageRecipe):
        return NativeCase.from_image(recipe, width, height, steps=steps, preview=True)
    return NativeCase.from_recipe(
        recipe,
        (width, height),
        duration_sec=duration_sec,
        generate_audio=generate_audio,
        audio_mode=audio_mode,
        first_frame_path=first_frame_path,
        last_frame_path=last_frame_path,
        steps=steps,
        preview=True,
    )


def _worker(
    channel: Connection,
    folder: Path,
    recipe: Recipe,
    init_params: dict[str, Any],
) -> None:
    from h3_combo.tela_assets import prepare_runtime
    from h3_combo.tela_benchmark import native_session

    cancel_signal: Any = init_params.get("cancel_signal")

    def progress(message: str, fraction: float | None = None) -> None:
        channel.send(("progress", message, fraction, None, None))

    def step_progress(
        message: str,
        fraction: float | None,
        step_num: int | None,
        preview_data_url: str | None = None,
    ) -> None:
        channel.send(("progress", message, fraction, step_num, preview_data_url))

    active_engine_ref: list[Any] = [None]
    stop_watcher = threading.Event()

    def _watch_cancel() -> None:
        while not stop_watcher.is_set():
            if cancel_signal is not None and cancel_signal.wait(timeout=0.15):
                eng = active_engine_ref[0]
                if eng is not None:
                    with suppress(Exception):
                        eng.cancel()
                time.sleep(0.1)

    watcher_thread: threading.Thread | None = None
    if cancel_signal is not None:
        watcher_thread = threading.Thread(
            target=_watch_cancel, name="h3-tela-cancel-watch", daemon=True
        )
        watcher_thread.start()

    with channel:
        try:
            worker_t0 = time.monotonic()
            root = Path.home() / ".cache/h3-combo/tela"
            root.mkdir(parents=True, exist_ok=True)
            lock = importlib.import_module("fcntl")
            with (root / "benchmark.lock").open("a") as handle:
                lock.flock(handle, lock.LOCK_EX | lock.LOCK_NB)
                progress("准备 Tela 运行环境")
                report: dict[str, Any] = {
                    # 持久化按 owner_id 隔离的编码缓存，卸载/切家族后同提示词依然秒命中。
                    "prompt_mode": "cache",
                    "preload_codecs": False,
                }
                persistent_cache = init_params.get("tela_cache_dir")
                if persistent_cache:
                    report["tela_cache_dir"] = str(persistent_cache)

                cached_rt = init_params.get("cached_runtime")
                need_slerp = bool(init_params.get("need_slerp", False))
                binary: Path | None = None
                if isinstance(cached_rt, dict):
                    cand_bin = Path(str(cached_rt.get("binary", "")))
                    cand_slerp = cached_rt.get("slerp_library")
                    slerp_matches = (
                        bool(cand_slerp) and Path(str(cand_slerp)).is_file()
                        if need_slerp
                        else not cand_slerp
                    )
                    if cand_bin.is_file() and slerp_matches:
                        binary = cand_bin
                        if cand_slerp:
                            report["slerp_library"] = Path(str(cand_slerp))
                if binary is None:
                    binary = prepare_runtime(root, report, creation=True, need_slerp=need_slerp)

                runtime_cache_payload = {
                    "binary": str(binary),
                    "slerp_library": (
                        str(report["slerp_library"]) if "slerp_library" in report else None
                    ),
                }
                runtime_prep_s = round(time.monotonic() - worker_t0, 3)

                hf_token: str | None = init_params.get("hf_token")
                del recipe

                def _prepare_request(
                    req: tuple[Any, ...],
                ) -> tuple[
                    Any,
                    str,
                    int,
                    int | None,
                    int,
                    tuple[Path, ...],
                    tuple[DecodedReferenceVideo, ...],
                    tuple[DecodedReferenceAudio, ...],
                ]:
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
                        ref_audio_paths_raw,
                        first_frame_raw,
                        last_frame_raw,
                        req_audio_mode,
                    ) = req
                    req_w, req_h = size
                    ref_video_paths = tuple(Path(p) for p in ref_video_paths_raw)
                    ref_audio_paths = tuple(Path(p) for p in ref_audio_paths_raw)
                    decoded_videos: tuple[DecodedReferenceVideo, ...] = ()
                    if ref_video_paths:
                        progress(f"正在解码 {len(ref_video_paths)} 段参考视频…")
                        decoded_videos = tuple(
                            decode_reference_video_for_tela(vp) for vp in ref_video_paths
                        )
                    decoded_audios: tuple[DecodedReferenceAudio, ...] = ()
                    if ref_audio_paths:
                        progress(f"正在解码 {len(ref_audio_paths)} 段参考音频…")
                        decoded_audios = tuple(
                            decode_reference_audio_for_tela(ap) for ap in ref_audio_paths
                        )
                    resolved_audio = _resolve_audio_mode(
                        req_audio_mode,
                        generate_audio=generate_audio,
                        decoded_videos=decoded_videos,
                        decoded_audios=decoded_audios,
                    )
                    case = _build_case(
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
                    return (
                        case,
                        prompt,
                        seed,
                        variation_seed,
                        variation_strength,
                        tuple(Path(p) for p in ref_paths_raw),
                        decoded_videos,
                        decoded_audios,
                    )

                first_prepared = None
                while first_prepared is None:
                    first_req = channel.recv()
                    if first_req is None:
                        return
                    if isinstance(first_req, tuple) and first_req and first_req[0] == "park":
                        channel.send(
                            ("parked", {"parked": False, "unload_s": 0.0}, None, None, None)
                        )
                        continue
                    first_prepared = _prepare_request(first_req)

                first_case = first_prepared[0]
                with native_session(
                    binary, folder / "models", first_case, report, progress, hf_token=hf_token
                ) as engine:
                    current = engine
                    count = 0
                    parked = False
                    last_checkpoint = first_case.checkpoint
                    pending: Any = first_prepared
                    first_prepared = None
                    while True:
                        if pending is None:
                            request = channel.recv()
                            if request is None:
                                return
                            if isinstance(request, tuple) and request and request[0] == "park":
                                ok, unload_s = current.park_vram()
                                parked = ok
                                channel.send(
                                    (
                                        "parked",
                                        {"parked": ok, "unload_s": unload_s},
                                        None,
                                        None,
                                        None,
                                    )
                                )
                                continue
                            pending = _prepare_request(request)
                            del request

                        (
                            next_case,
                            prompt,
                            seed,
                            variation_seed,
                            variation_strength,
                            ref_paths,
                            decoded_videos,
                            decoded_audios,
                        ) = pending
                        pending = None
                        if cancel_signal is not None and cancel_signal.is_set():
                            cancel_signal.clear()
                            channel.send(("cancelled", "Tela 任务已优雅取消", None, None, None))
                            del prompt, decoded_videos, decoded_audios
                            continue
                        reconf_fetch_s = 0.0
                        reconfigure_s = 0.0
                        active_opts = list(report["options"])
                        checkpoint_changed = count > 0 and next_case.checkpoint != last_checkpoint
                        if (
                            count > 0
                            or tuple(current.build_options(next_case)) != current.active_options
                        ):
                            current, active_opts, reconf_fetch_s, reconfigure_s = (
                                current.reconfigure(next_case, progress, hf_token=hf_token)
                            )
                        last_checkpoint = next_case.checkpoint
                        resumed_from_park = parked
                        parked = False
                        output = folder / ("output.png" if next_case.is_image else "output.mp4")
                        active_engine_ref[0] = current
                        try:
                            metrics, media = current.generate(
                                prompt,
                                seed,
                                output,
                                progress,
                                variation_seed,
                                variation_strength,
                                reference_paths=ref_paths,
                                decoded_videos=decoded_videos,
                                decoded_audios=decoded_audios,
                                step_progress=step_progress,
                            )
                        except (TelaCancelledError, InterruptedError, RuntimeError) as exc:
                            if isinstance(exc, (TelaCancelledError, InterruptedError)) or (
                                cancel_signal is not None and cancel_signal.is_set()
                            ):
                                if cancel_signal is not None:
                                    cancel_signal.clear()
                                channel.send(
                                    (
                                        "cancelled",
                                        "Tela 任务已在步边界优雅取消（驻留显存权重已保留）",
                                        None,
                                        None,
                                        None,
                                    )
                                )
                                count += 1
                                del prompt, decoded_videos, decoded_audios
                                continue
                            raise
                        finally:
                            active_engine_ref[0] = None
                        eff_load_s = (
                            round(float(report["load_s"]) + reconfigure_s, 3)
                            if not count
                            else reconfigure_s
                        )
                        metrics.update(
                            slerp_available=(
                                "slerp_library" in report and not next_case.is_ideogram
                            ),
                            media=media,
                            options=active_opts,
                            engine_reused=count > 0,
                            resumed_from_park=resumed_from_park,
                            runtime_prep_s=runtime_prep_s if not count else 0.0,
                            fetch_s=report["fetch_s"] if not count else reconf_fetch_s,
                            load_s=eff_load_s,
                            reconfigure_s=reconfigure_s,
                            session_run=count + 1,
                            _runtime_cache=runtime_cache_payload,
                        )
                        metrics["diagnostics"] = _diagnose_timings(
                            metrics,
                            engine_reused=count > 0,
                            resumed_from_park=resumed_from_park,
                            reconfigure_s=reconfigure_s,
                            load_s=eff_load_s,
                            checkpoint_changed=checkpoint_changed,
                        )
                        channel.send(("done", metrics, None, None, None))
                        count += 1
                        del prompt, decoded_videos, decoded_audios
        except (EOFError, BrokenPipeError):
            return
        except Exception as exc:
            error = re.sub(r"https?://\S+|hf_[a-zA-Z0-9]{20,}", "[已隐藏]", str(exc))
            channel.send(("error", f"{type(exc).__name__}: {error[:1500]}", None, None, None))
        finally:
            stop_watcher.set()
            if watcher_thread is not None and watcher_thread.is_alive():
                watcher_thread.join(timeout=1.0)


def _receive(
    channel: Connection,
    cancel: threading.Event,
    start: float,
    notify: SessionNotify,
    *,
    cancel_signal: Any = None,
    cancel_grace_s: float = 8.0,
) -> dict[str, Any]:
    cancel_sent_at: float | None = None
    while True:
        now = time.monotonic()
        if now - start > 7200:
            raise TimeoutError("Tela 任务超时")
        if cancel.is_set():
            if cancel_signal is None:
                raise InterruptedError("Tela 任务已取消")
            if cancel_sent_at is None:
                cancel_signal.set()
                cancel_sent_at = now
                notify("正在步边界优雅中止渲染（保留驻留显存权重）…", None, None, None)
            elif now - cancel_sent_at >= cancel_grace_s:
                raise InterruptedError("Tela 优雅取消超时，将回退强停子进程")
        if not channel.poll(0.15):
            continue
        packet = channel.recv()
        kind, result, fraction = packet[0], packet[1], packet[2]
        step_num = packet[3] if len(packet) > 3 else None
        preview_url = packet[4] if len(packet) > 4 else None
        if kind == "progress":
            if cancel_sent_at is None:
                notify(result, fraction, step_num, preview_url)
            continue
        if kind == "cancelled":
            raise _HotCancelledError(str(result or "Tela 任务已优雅取消"))
        if kind == "error":
            if cancel_sent_at is not None:
                raise InterruptedError("Tela 任务已取消")
            raise RuntimeError(result)
        if kind != "done" or not isinstance(result, dict):
            raise RuntimeError("Tela 子进程返回无效结果")
        if cancel_sent_at is not None:
            raise _HotCancelledError("Tela 任务在收尾阶段取消（驻留显存已保留）")
        return result


def _owner_cache_dir(cache_dir: Path | None, owner_id: str | None) -> str | None:
    if cache_dir is None:
        return None
    slug = re.sub(r"[^a-zA-Z0-9._-]", "_", (owner_id or "").strip())[:64] or "_anon"
    target = cache_dir / "tela-cache" / slug
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


class TelaSession:
    """仅队列 worker 在执行中操作会话，空闲软停泊/彻底释放由队列锁保护。"""

    def __init__(
        self,
        idle_s: int,
        *,
        hf_token: str | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.idle_s = idle_s
        self.hf_token = hf_token
        self.cache_dir = cache_dir
        self.last_used = 0.0
        self.key: tuple[Any, ...] | None = None
        self.active_recipe: Recipe | None = None
        self.active_video_mode: Literal["t2v", "fl2va", "ref2va"] | None = None
        self._parked = False
        self._parked_at = 0.0
        self._runtime_cache: dict[bool, dict[str, Any]] = {}
        self._process: mp.process.BaseProcess | None = None
        self._channel: Connection | None = None
        self._cancel_signal: Any = None
        self._scratch: tempfile.TemporaryDirectory[str] | None = None

    @property
    def ready(self) -> bool:
        return self.key is not None and self._process is not None and self._process.is_alive()

    @property
    def parked(self) -> bool:
        return self.ready and self._parked

    @property
    def idle_remaining_s(self) -> float | None:
        if not self.ready:
            return None
        anchor = self._parked_at if self._parked else self.last_used
        return max(0.0, self.idle_s - (time.monotonic() - anchor))

    def expire(self) -> None:
        if not self.key:
            return
        if not self.ready:
            self.close()
            return
        now = time.monotonic()
        if not self._parked:
            if now - self.last_used >= self.idle_s:
                ok, _ = self.park()
                if not ok:
                    self.close()
        elif now - self._parked_at >= self.idle_s:
            # 停泊后再空闲一个周期则彻底释放主机内存
            self.close()

    def park(self) -> tuple[bool, float]:
        """软卸载：通过原生 tela_free_vram 归还显存，权重热停泊在主机内存以便下次秒恢复。"""
        if not self.ready or self._channel is None:
            return False, 0.0
        if self._parked:
            return True, 0.0
        t0 = time.monotonic()
        try:
            self._channel.send(("park",))
            if not self._channel.poll(30.0):
                logger.warning("tela_free_vram 响应超时，回退彻底释放")
                unload_s = self.close(abort=True)
                return False, unload_s
            packet = self._channel.recv()
            if packet[0] == "parked" and isinstance(packet[1], dict) and packet[1].get("parked"):
                self._parked = True
                self._parked_at = time.monotonic()
                unload_s = float(packet[1].get("unload_s", round(time.monotonic() - t0, 3)))
                logger.info("已热停泊 Tela 引擎（显存已归零，耗时 %.3fs）", unload_s)
                return True, unload_s
            return False, round(time.monotonic() - t0, 3)
        except Exception as exc:
            logger.warning("Tela 软停泊失败，将回退彻底释放：%s", exc)
            unload_s = self.close(abort=True)
            return False, unload_s

    def close(self, *, abort: bool = False) -> float:
        t0 = time.monotonic()
        process, channel = self._process, self._channel
        had_proc = process is not None
        self.key = None
        self.active_recipe = None
        self.active_video_mode = None
        self._parked = False
        self._parked_at = 0.0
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
        if self._scratch:
            self._scratch.cleanup()
            self._scratch = None
        self._cancel_signal = None
        unload_s = round(time.monotonic() - t0, 3)
        if had_proc:
            logger.info("已彻底释放 Tela 引擎（含主机内存，耗时 %.3fs）", unload_s)
        return unload_s

    def _start(self, recipe: Recipe, init_params: dict[str, Any]) -> None:
        ctx = mp.get_context("spawn")
        self._scratch = tempfile.TemporaryDirectory(prefix="h3-tela-")
        self._cancel_signal = ctx.Event()
        worker_params = {**init_params, "cancel_signal": self._cancel_signal}
        self._channel, child = ctx.Pipe()
        with child:
            process = ctx.Process(
                target=_worker,
                args=(child, Path(self._scratch.name), recipe, worker_params),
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
        notify: SessionNotify,
        *,
        owner_id: str | None = None,
        duration_sec: float = 5.0,
        generate_audio: bool = True,
        steps: int | None = None,
        variation_seed: int | None = None,
        variation_strength: int = 0,
        reference_paths: tuple[Path, ...] = (),
        reference_video_paths: tuple[Path, ...] = (),
        reference_audio_paths: tuple[Path, ...] = (),
        first_frame_path: Path | None = None,
        last_frame_path: Path | None = None,
        audio_mode: RequestedAudioMode = "auto",
        video_mode: Literal["t2v", "fl2va", "ref2va"] | None = None,
    ) -> dict[str, Any]:
        start = time.monotonic()
        image = isinstance(recipe, ImageRecipe)
        is_ideogram = isinstance(recipe, ImageRecipe) and recipe.model == "ideogram-4.6"
        relay_x2 = isinstance(recipe, VideoRecipe) and recipe.upscaler == "relayvsr-x2"
        eff_steps = steps if steps is not None else recipe.steps
        needs_slerp = (0 < variation_strength < 100) and not is_ideogram
        # 同模型家族跨用户共享常驻 CUDA 子进程与持久化文本编码缓存：
        # 常规任务走官方最新 Tela v0.6.3（R580+ cu134 L2::cache_hint），
        # 仅在显式请求中间 SLERP 随机度 (1..99%) 时按需切换 SM 8.9 libtela-slerp.so；
        # 若当前已驻留 SLERP 子进程，后续 0%/100% 任务继续复用避免无谓重装。
        reuse_existing = (
            self.ready
            and self.key is not None
            and self.key[:2] == (is_ideogram, relay_x2)
            and (not needs_slerp or bool(self.key[2]))
        )
        eff_slerp = bool(self.key[2]) if (reuse_existing and self.key is not None) else needs_slerp
        key: tuple[Any, ...] = (is_ideogram, relay_x2, eff_slerp)
        init_params: dict[str, Any] = {
            "hf_token": self.hf_token,
            "tela_cache_dir": _owner_cache_dir(self.cache_dir, None),
            "need_slerp": eff_slerp,
            "cached_runtime": self._runtime_cache.get(eff_slerp),
        }
        prev_unload_s = 0.0
        spawn_t0 = time.monotonic()
        spawned_new = False
        prev_label = self.active_recipe.label if self.active_recipe is not None else None
        next_label = recipe.label
        try:
            if not reuse_existing:
                prev_unload_s = self.close()
                if prev_label:
                    notify(f"正在卸载 {prev_label} 并切换载入 {next_label}…", None, 0, None)
                else:
                    notify(f"首次装载 Tela 引擎（{next_label}）…", None, 0, None)
                self._start(recipe, init_params)
                spawned_new = True
            elif self._parked:
                notify("从主机内存热恢复 Tela 引擎（跳过磁盘重读）", None, 0, None)
            else:
                notify("复用已驻留的 Tela 引擎", None, 0, None)
            spawn_s = round(time.monotonic() - spawn_t0, 3) if spawned_new else 0.0
            channel = self._channel
            assert channel and self._scratch
            if self._cancel_signal is not None:
                self._cancel_signal.clear()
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
                    tuple(str(p) for p in reference_audio_paths),
                    str(first_frame_path) if first_frame_path else None,
                    str(last_frame_path) if last_frame_path else None,
                    audio_mode,
                )
            )
            result = _receive(
                channel,
                cancel,
                start,
                notify,
                cancel_signal=self._cancel_signal,
            )
            rt_cache = result.pop("_runtime_cache", None)
            if isinstance(rt_cache, dict) and rt_cache.get("binary"):
                self._runtime_cache[needs_slerp] = rt_cache
            filename = "output.png" if image else "output.mp4"
            shutil.move(Path(self._scratch.name) / filename, output)
        except _HotCancelledError:
            # 优雅热取消成功：保留常驻进程与已装载的 DiT 权重，下次提交 0s 复用
            self.key = key
            self.active_recipe = recipe
            self.active_video_mode = None if image else video_mode
            self._parked = False
            self._parked_at = 0.0
            self.last_used = time.monotonic()
            if self._cancel_signal is not None:
                self._cancel_signal.clear()
            logger.info("Tela 任务已热取消并保留常驻显存权重（%s）", recipe.label)
            raise InterruptedError("Tela 任务已在步边界优雅取消（已保留驻留显存权重）") from None
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            self.close(abort=True)
            raise RuntimeError("Tela 子进程异常退出，请检查 CUDA 日志") from exc
        except Exception:
            self.close(abort=True)
            raise
        else:
            self.key = key
            self.active_recipe = recipe
            self.active_video_mode = None if image else video_mode
            self._parked = False
            self._parked_at = 0.0
            self.last_used = time.monotonic()
            result["spawn_s"] = spawn_s
            if prev_unload_s > 0.0:
                result["prev_unload_s"] = prev_unload_s
            result["total_s"] = round(self.last_used - start, 4)
            return result
