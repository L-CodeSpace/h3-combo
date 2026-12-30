"""Tela 0.6.1 的最小 C ABI 绑定，按发行包 include/tela/engine.h 校验布局。"""

from __future__ import annotations

import ctypes as ct
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class Inputs(ct.Structure):
    # P0 仅传入文本和生成参数。未使用的参考图、音轨等成员保持零初始化。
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
    # 所有指针均由引擎持有，仅在下一次 render 或 close 之前有效。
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


def load_library(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.tela_inputs_bytes.restype = lib.tela_outputs_bytes.restype = ct.c_size_t
    layout = (lib.tela_abi_version(), lib.tela_inputs_bytes(), lib.tela_outputs_bytes())
    if layout != (5, ct.sizeof(Inputs), ct.sizeof(Outputs)):
        raise RuntimeError(f"Tela ABI 或输入输出结构不兼容 {layout}")
    lib.tela_open.argtypes = [ct.POINTER(ct.c_char_p), ct.c_int]
    lib.tela_open.restype = ct.c_void_p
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


@contextmanager
def relay_timing(lib: ct.CDLL, engine: int) -> Iterator[list[float]]:
    """ABI 5 的进度事件首字段是 stage。只记录 H3 解码结束与超分编码开始。"""
    marks: list[float] = []

    def observe(_ctx: int | None, event: ct._Pointer[ct.c_int]) -> None:
        if event and ((not marks and event[0] == 6) or (len(marks) == 1 and event[0] == 0)):
            marks.append(time.monotonic())

    lib.tela_set_progress.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
    lib.tela_set_progress.restype = None
    callback = ct.CFUNCTYPE(None, ct.c_void_p, ct.POINTER(ct.c_int))(observe)
    lib.tela_set_progress(engine, callback, None)
    try:
        yield marks
        if len(marks) != 2:
            raise ValueError("Tela 未报告完整的 H3 → RelayVSR 阶段切换")
    finally:
        lib.tela_set_progress(engine, None, None)


def render(
    lib: ct.CDLL,
    engine: int,
    inputs: Inputs,
    variation_seed: int | None = None,
    variation_strength: int = 0,
) -> Outputs:
    result = Outputs()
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
        raise RuntimeError(lib.tela_error(engine).decode(errors="replace"))
    return result
