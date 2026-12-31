"""Tela 0.6.3 的最小 C ABI 绑定，按发行包 native/include/tela/engine.h 校验布局。"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

PreviewFrame = tuple[bytes, int, int]
ProgressEventCallback = Callable[[int, int, int, float, PreviewFrame | None], None]


class TelaCancelledError(InterruptedError):
    """Tela 原生 tela_cancel 在步边界优雅中止渲染（驻留显存权重保持完好）。"""


STAGE_ENCODE_START = 0
STAGE_ENCODE_DONE = 1
STAGE_SAMPLE_START = 2
STAGE_BLOCK = 3
STAGE_STEP_X0 = 4
STAGE_DECODE_START = 5
STAGE_DECODE_DONE = 6
STAGE_DONE = 7
STAGE_CALIBRATE = 8


class Picture(ct.Structure):
    """单张参考图片（<Picture 1..N> 或 Ideogram 4.6 --ref），RGB24 [height, width]。"""

    _fields_ = [
        ("rgb", ct.c_void_p),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("megapixels", ct.c_double),
        ("window_mask", ct.c_uint64),
    ]


class Video(ct.Structure):
    """单段参考视频（<Video 1..K>），RGB24 [frames, height, width] + 可选 32kHz 立体声 PCM。"""

    _fields_ = [
        ("rgb", ct.c_void_p),
        ("frames", ct.c_int),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("fps", ct.c_float),
        ("megapixels", ct.c_double),
        ("audio", ct.c_void_p),
        ("audio_samples", ct.c_int),
        ("audio_rate", ct.c_int),
        ("audio_channels", ct.c_int),
        ("window_mask", ct.c_uint64),
    ]


class AudioRef(ct.Structure):
    """独立参考音频（<Audio 1..4>），32kHz float32 PCM [samples, channels]。"""

    _fields_ = [
        ("pcm", ct.c_void_p),
        ("samples", ct.c_int),
        ("rate", ct.c_int),
        ("channels", ct.c_int),
    ]


class Inputs(ct.Structure):
    """Tela C ABI 渲染输入结构，未使用的参考视频/音轨字段保持零初始化。"""

    _fields_ = [
        ("guide", ct.c_void_p),
        ("guide_shape", ct.c_int * 3),
        ("guide_fps", ct.c_float),
        ("sheet", ct.c_void_p),
        ("sheet_shape", ct.c_int * 2),
        ("prompt", ct.c_char_p),
        ("audio", ct.c_void_p),
        ("audio_shape", ct.c_int * 3),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("frames", ct.c_int),
        ("seed", ct.c_uint64),
        ("request", ct.c_void_p),
        ("sheets", ct.c_void_p),
        ("sheet_count", ct.c_int),
        ("negative", ct.c_char_p),
        ("cfg", ct.c_float),
        ("guides", ct.c_void_p),
        ("guide_count", ct.c_int),
        ("audio_refs", ct.c_void_p),
        ("audio_ref_count", ct.c_int),
    ]


class Outputs(ct.Structure):
    """所有指针均由 Tela 引擎持有，仅在下一次 render 或 close 之前有效。"""

    _fields_ = [
        ("rgb", ct.c_void_p),
        ("frames", ct.c_int),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("audio", ct.c_void_p),
        ("samples", ct.c_int),
        ("rate", ct.c_int),
        ("latent", ct.c_void_p),
        ("latent_size", ct.c_size_t),
        ("cache_hit", ct.c_int),
        ("encode_ms", ct.c_double),
        ("pack_ms", ct.c_double),
        ("sample_ms", ct.c_double),
        ("decode_ms", ct.c_double),
        ("restore_ms", ct.c_double),
        ("step_ms", ct.POINTER(ct.c_double)),
        ("steps", ct.c_int),
        ("peak_bytes", ct.c_size_t),
    ]


class ProgressEvent(ct.Structure):
    """Tela C ABI 实时进度事件结构体（与 engine.h::tela_progress_event 逐字节对齐）。"""

    _fields_ = [
        ("stage", ct.c_int),
        ("step", ct.c_int),
        ("steps", ct.c_int),
        ("block", ct.c_int),
        ("blocks", ct.c_int),
        ("frames", ct.c_int),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("video_t", ct.c_int),
        ("video_h", ct.c_int),
        ("video_w", ct.c_int),
        ("packed_rows", ct.c_int),
        ("resident_blocks", ct.c_int),
        ("total_blocks", ct.c_int),
        ("is_spark", ct.c_int),
        ("spark_topk", ct.c_float),
        ("cc", ct.c_int),
        ("gpu_name", ct.c_char_p),
        ("quant", ct.c_char_p),
        ("vram_budget", ct.c_size_t),
        ("stream_bytes", ct.c_size_t),
        ("stage_ms", ct.c_double),
        ("encode_ms", ct.c_double),
        ("dit_ms", ct.c_double),
        ("decode_ms", ct.c_double),
        ("denoised", ct.c_void_p),
        ("is_device", ct.c_int),
        ("cuda_stream", ct.c_void_p),
        ("label", ct.c_char_p),
        ("decoded_rgb", ct.c_void_p),
        ("decoded_w", ct.c_int),
        ("decoded_h", ct.c_int),
        ("latent_channels", ct.c_int),
        ("step_tflops", ct.c_double),
    ]


PROGRESS_CB_TYPE = ct.CFUNCTYPE(None, ct.c_void_p, ct.POINTER(ProgressEvent))


def load_library(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.tela_inputs_bytes.restype = lib.tela_outputs_bytes.restype = ct.c_size_t
    lib.tela_picture_bytes.restype = lib.tela_video_bytes.restype = ct.c_size_t
    audio_ref_ok = True
    if hasattr(lib, "tela_audio_ref_bytes"):
        lib.tela_audio_ref_bytes.restype = ct.c_size_t
        audio_ref_ok = lib.tela_audio_ref_bytes() == ct.sizeof(AudioRef)
    layout = (
        lib.tela_abi_version(),
        lib.tela_inputs_bytes(),
        lib.tela_outputs_bytes(),
        lib.tela_picture_bytes(),
        lib.tela_video_bytes(),
    )
    if (
        layout != (5, ct.sizeof(Inputs), ct.sizeof(Outputs), ct.sizeof(Picture), ct.sizeof(Video))
        or not audio_ref_ok
    ):
        raise RuntimeError(f"Tela ABI 或输入输出结构不兼容 {layout}")
    lib.tela_open.argtypes = [ct.POINTER(ct.c_char_p), ct.c_int]
    lib.tela_open.restype = ct.c_void_p
    if hasattr(lib, "tela_set"):
        lib.tela_set.argtypes = [ct.c_void_p, ct.POINTER(ct.c_char_p), ct.c_int]
        lib.tela_set.restype = ct.c_int
    if hasattr(lib, "tela_free_vram"):
        lib.tela_free_vram.argtypes = [ct.c_void_p]
        lib.tela_free_vram.restype = ct.c_int
    if hasattr(lib, "tela_cancel"):
        lib.tela_cancel.argtypes = [ct.c_void_p]
        lib.tela_cancel.restype = None
    if hasattr(lib, "tela_set_progress") and hasattr(lib, "tela_progress_event_bytes"):
        lib.tela_progress_event_bytes.restype = ct.c_size_t
        if lib.tela_progress_event_bytes() == ct.sizeof(ProgressEvent):
            lib.tela_set_progress.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
            lib.tela_set_progress.restype = None
            lib._h3_progress_supported = True  # type: ignore[attr-defined]
    lib.tela_render.argtypes = [ct.c_void_p, ct.POINTER(Inputs), ct.POINTER(Outputs)]
    lib.tela_render.restype = ct.c_int
    lib.tela_error.argtypes = [ct.c_void_p]
    lib.tela_error.restype = ct.c_char_p
    lib.tela_close.argtypes = [ct.c_void_p]
    lib.tela_close.restype = None
    return lib


@contextmanager
def open_engine(lib: ct.CDLL, options: list[str]) -> Iterator[int]:
    args = (ct.c_char_p * len(options))(*(opt.encode() for opt in options))
    engine = lib.tela_open(args, len(args))
    if not engine:
        raise RuntimeError(lib.tela_error(None).decode(errors="replace"))
    try:
        yield engine
    finally:
        lib.tela_close(engine)


def set_options(lib: ct.CDLL, engine: int, options: list[str]) -> None:
    """调用原生 tela_set 原地热切换参数，底层自动保留未变化的 DiT 与文本编码器权重。"""
    if not hasattr(lib, "tela_set"):
        raise RuntimeError("当前 Tela 运行库不支持 tela_set 原地热切换")
    args = (ct.c_char_p * len(options))(*(opt.encode() for opt in options))
    error = lib.tela_set(engine, args, len(args))
    if error:
        raise RuntimeError(lib.tela_error(engine).decode(errors="replace"))


def free_vram(lib: ct.CDLL, engine: int) -> bool:
    """调用原生 tela_free_vram 将 DiT 权重热停泊至主机内存并归还全部显存。"""
    if not hasattr(lib, "tela_free_vram"):
        return False
    error = lib.tela_free_vram(engine)
    if error:
        raise RuntimeError(lib.tela_error(engine).decode(errors="replace"))
    return True


def cancel_engine(lib: ct.CDLL, engine: int) -> bool:
    """调用原生 tela_cancel 在当前步边界优雅中止渲染，保留已驻留显存权重。"""
    if not engine or not hasattr(lib, "tela_cancel"):
        return False
    lib.tela_cancel(engine)
    return True


@contextmanager
def progress_scope(
    lib: ct.CDLL,
    engine: int,
    on_event: ProgressEventCallback | None,
) -> Iterator[None]:
    """在单次 render 期间挂载轻量原生进度回调，退出时自动清除（零额外开销）。"""
    if on_event is None or not getattr(lib, "_h3_progress_supported", False):
        yield
        return

    def _trampoline(_ctx: int, ptr: ct.POINTER(ProgressEvent)) -> None:  # type: ignore[valid-type]
        if not ptr:
            return
        ev = ptr.contents
        stage = int(ev.stage)
        preview: PreviewFrame | None = None
        if stage == STAGE_STEP_X0 and ev.decoded_rgb and ev.decoded_w > 0 and ev.decoded_h > 0:
            # 必须在 C 回调返回前立即拷贝 RGB24 字节，指针在回调返回后即失效
            with suppress(Exception):
                w, h = int(ev.decoded_w), int(ev.decoded_h)
                if w <= 4096 and h <= 4096:
                    preview = (ct.string_at(ev.decoded_rgb, w * h * 3), w, h)
        with suppress(Exception):
            on_event(stage, int(ev.step), int(ev.steps), float(ev.stage_ms), preview)

    cb = PROGRESS_CB_TYPE(_trampoline)
    lib.tela_set_progress(engine, ct.cast(cb, ct.c_void_p), None)
    try:
        yield
    finally:
        lib.tela_set_progress(engine, None, None)


def render(
    lib: ct.CDLL,
    engine: int,
    inputs: Inputs,
    variation_seed: int | None = None,
    variation_strength: int = 0,
    on_progress: ProgressEventCallback | None = None,
) -> Outputs:
    result = Outputs()
    with progress_scope(lib, engine, on_progress):
        if variation_seed is None:
            error = lib.tela_render(engine, ct.byref(inputs), ct.byref(result))
        else:
            if not hasattr(lib, "tela_render_slerp"):
                raise RuntimeError("当前 Tela 运行库不支持中间随机程度，请使用 0% 或 100%")
            slerp = lib.tela_render_slerp
            slerp.argtypes = [*lib.tela_render.argtypes, ct.c_uint64, ct.c_uint]
            slerp.restype = ct.c_int
            error = slerp(
                engine, ct.byref(inputs), ct.byref(result), variation_seed, variation_strength
            )
    if error:
        err_msg = lib.tela_error(engine).decode(errors="replace")
        if "cancel" in err_msg.lower():
            raise TelaCancelledError(err_msg)
        raise RuntimeError(err_msg)
    return result
