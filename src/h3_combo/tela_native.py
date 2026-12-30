"""Tela 0.6.1 的最小 C ABI 绑定，按发行包 native/include/tela/engine.h 校验布局。"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class Picture(ct.Structure):
    """单张参考图片（<Picture 1..N> 或 Ideogram 4.6 --ref），RGB24 [height, width]。"""

    _fields_ = [
        ("rgb", ct.c_void_p),
        ("width", ct.c_int),
        ("height", ct.c_int),
        ("megapixels", ct.c_double),
        ("window_mask", ct.c_uint64),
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


def load_library(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.tela_inputs_bytes.restype = lib.tela_outputs_bytes.restype = ct.c_size_t
    lib.tela_picture_bytes.restype = ct.c_size_t
    layout = (
        lib.tela_abi_version(),
        lib.tela_inputs_bytes(),
        lib.tela_outputs_bytes(),
        lib.tela_picture_bytes(),
    )
    if layout != (5, ct.sizeof(Inputs), ct.sizeof(Outputs), ct.sizeof(Picture)):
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
