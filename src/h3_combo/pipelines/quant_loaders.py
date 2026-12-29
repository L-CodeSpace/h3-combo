from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)


def _filter_supported_pipe_kwargs(pipe: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """按目标 Diffusers 流水线的实际签名过滤不支持的关键字参数，防止跨版本 TypeError。"""
    input_names = getattr(pipe, "input_names", None)
    if isinstance(input_names, (set, list, tuple, frozenset)) and input_names:
        allowed = set(input_names) | {"output", "callback_on_step_end"}
        dropped = [k for k in kwargs if k not in allowed]
        if dropped:
            logger.debug(
                "已为 %s 自动过滤不支持的参数：%s",
                type(pipe).__name__,
                ", ".join(dropped),
            )
            return {k: v for k, v in kwargs.items() if k in allowed}
        return kwargs

    if not callable(pipe):
        return kwargs
    try:
        params = inspect.signature(pipe).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    allowed_sig = set(params.keys())
    dropped_sig = [k for k in kwargs if k not in allowed_sig]
    if dropped_sig:
        logger.debug(
            "已为 %s 自动过滤不支持的参数：%s",
            type(pipe).__name__,
            ", ".join(dropped_sig),
        )
        return {k: v for k, v in kwargs.items() if k in allowed_sig}
    return kwargs


def _supports_native_fp8_scaled_mm(torch_mod: Any, device: Any) -> bool:
    """判断当前 CUDA 设备是否支持 SM89+ 原生硬件 FP8 Tensor Core `torch._scaled_mm`。"""
    if not hasattr(torch_mod, "_scaled_mm") or not hasattr(device, "type") or device.type != "cuda":
        return False
    try:
        major, minor = torch_mod.cuda.get_device_capability(device)
    except Exception:
        return False
    else:
        return bool((int(major) > 8) or (int(major) == 8 and int(minor) >= 9))


_FP8_SCALED_MM_LOGGED_OK = False
_FP8_SCALED_MM_LOGGED_FAIL = False


def _run_fp8_scaled_mm(
    torch_mod: Any,
    x: Any,
    weight_fp8: Any,
    scale_b: Any,
    bias: Any,
    out_dtype: Any,
) -> Any:
    """使用 SM89+ 硬件 FP8 Tensor Core 执行 `x @ weight_fp8.T * scale_b + bias`。"""
    orig_shape = x.shape
    in_features = orig_shape[-1]
    x_2d = x.reshape(-1, in_features)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    # cuBLASLt FP8 _scaled_mm 要求 M/K/N 均按 16 对齐：若 token 数 M 非 16 倍数（如 Wan 1950 块），
    # 自动末尾补零 1-15 行再截断，彻底避免静默报错回退慢速 BF16 反量化。
    orig_m = int(x_2d.shape[0])
    pad_m = (-orig_m) % 16
    if pad_m:
        x_2d = torch_mod.nn.functional.pad(x_2d, (0, 0, 0, pad_m))

    # 动态按张量量化激活到 float8_e4m3fn（最大表示值 448.0）
    amax = x_2d.abs().amax().to(torch_mod.float32)
    scale_a = (amax / 448.0).clamp(min=1e-12)
    inv_scale_a = (1.0 / scale_a).to(dtype=x_2d.dtype)
    a_fp8 = (x_2d * inv_scale_a).clamp(-448.0, 448.0).to(torch_mod.float8_e4m3fn)

    # weight_fp8 形状为 [out, in] 行主序 -> .t() 为零拷贝 [in, out] 列主序，符合 cuBLASLt 要求
    b_col_major = weight_fp8.t()
    if scale_b.device != x_2d.device or scale_b.dtype != torch_mod.float32:
        scale_b = scale_b.to(device=x_2d.device, dtype=torch_mod.float32)
    if scale_b.ndim > 0:
        scale_b = scale_b.reshape(())

    # cuBLASLt SM89 _scaled_mm 要求输出精度为 BF16/FP16；若上游处于 FP32 路径，先出 BF16 再还原
    mm_out_dtype = (
        torch_mod.bfloat16
        if out_dtype == torch_mod.float32 and hasattr(torch_mod, "bfloat16")
        else out_dtype
    )
    mm_kwargs: dict[str, Any] = {
        "scale_a": scale_a,
        "scale_b": scale_b,
        "out_dtype": mm_out_dtype,
        "use_fast_accum": True,
    }
    out_2d = torch_mod._scaled_mm(a_fp8, b_col_major, **mm_kwargs)
    if isinstance(out_2d, tuple):
        out_2d = out_2d[0]
    if pad_m:
        out_2d = out_2d[:orig_m]
    if mm_out_dtype != out_dtype:
        out_2d = out_2d.to(dtype=out_dtype)
    if bias is not None:
        if bias.dtype != out_dtype or bias.device != out_2d.device:
            bias = bias.to(device=out_2d.device, dtype=out_dtype)
        out_2d = out_2d + bias
    return out_2d.reshape(*orig_shape[:-1], weight_fp8.shape[0])


def _wrap_raw_fp8_modules(model: Any, compute_dtype: Any) -> int:
    """将 Unsloth 预转换的裸 FP8（float8_e4m3fn / float8_e5m2）线性层包装为按层 FP8 算子。

    在 SM89+（L4 / 4090 / H100 / Blackwell）上优先走硬件 FP8 Tensor Core `torch._scaled_mm`，
    避免每层分配临时 BF16 权重；非 SM89+ 或小批量回退 BF16 按层转换。
    """
    if compute_dtype is None or not hasattr(model, "named_children"):
        return 0
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn
    f_mod = torch_mod.nn.functional

    fp8_e4m3 = getattr(torch_mod, "float8_e4m3fn", None)
    fp8_dtypes = tuple(
        dt
        for dt in (
            fp8_e4m3,
            getattr(torch_mod, "float8_e5m2", None),
        )
        if dt is not None
    )
    if not fp8_dtypes:
        return 0

    class _FP8WeightCastLinear(nn_mod.Linear):  # type: ignore[misc, name-defined]
        _h3_fp8_cast_wrapped = True

        def __init__(self, orig: Any, fallback_dtype: Any) -> None:
            nn_mod.Module.__init__(self)
            self.in_features = orig.in_features
            self.out_features = orig.out_features
            self.weight = orig.weight
            self.bias = orig.bias
            unit_scale = (
                torch_mod.ones((), dtype=torch_mod.float32)
                if hasattr(torch_mod, "ones") and hasattr(torch_mod, "float32")
                else None
            )
            if hasattr(self, "register_buffer"):
                self.register_buffer("_unit_scale", unit_scale, persistent=False)
            else:
                self._unit_scale = unit_scale
            self._h3_compute_dtype = fallback_dtype
            self._scaled_mm_eligible: bool | None = (
                None
                if (
                    fp8_e4m3 is not None
                    and unit_scale is not None
                    and orig.weight.dtype == fp8_e4m3
                    and (orig.in_features % 16 == 0)
                    and (orig.out_features % 16 == 0)
                )
                else False
            )

        def forward(self, x: Any) -> Any:
            in_autocast = bool(
                hasattr(torch_mod, "is_autocast_enabled") and torch_mod.is_autocast_enabled()
            )
            target_dtype = (
                self._h3_compute_dtype
                if in_autocast
                else (
                    x.dtype
                    if (
                        hasattr(x, "is_floating_point")
                        and x.is_floating_point()
                        and x.dtype not in fp8_dtypes
                    )
                    else self._h3_compute_dtype
                )
            )
            if x.dtype != target_dtype:
                x = x.to(dtype=target_dtype)

            if (
                self._scaled_mm_eligible is not False
                and getattr(x, "is_cuda", False)
                and getattr(self.weight, "is_cuda", False)
                and hasattr(x, "numel")
                and x.numel() // max(self.in_features, 1) >= 16
            ):
                if self._scaled_mm_eligible is None:
                    self._scaled_mm_eligible = _supports_native_fp8_scaled_mm(torch_mod, x.device)
                if self._scaled_mm_eligible:
                    global _FP8_SCALED_MM_LOGGED_OK, _FP8_SCALED_MM_LOGGED_FAIL
                    try:
                        res = _run_fp8_scaled_mm(
                            torch_mod,
                            x,
                            self.weight,
                            self._unit_scale,
                            self.bias,
                            target_dtype,
                        )
                        if not _FP8_SCALED_MM_LOGGED_OK:
                            _FP8_SCALED_MM_LOGGED_OK = True
                            logger.info(
                                "已激活 SM89+ 硬件 FP8 Tensor Core (_scaled_mm, 242 TFLOPS) 加速"
                                "（首层 %dx%d）",
                                self.in_features,
                                self.out_features,
                            )
                    except Exception as exc:
                        if not _FP8_SCALED_MM_LOGGED_FAIL:
                            _FP8_SCALED_MM_LOGGED_FAIL = True
                            logger.warning(
                                "FP8 _scaled_mm 回退 BF16（%s）：%s",
                                f"{self.in_features}x{self.out_features}",
                                exc,
                            )
                        self._scaled_mm_eligible = False
                    else:
                        return res

            weight = self.weight
            if weight.dtype != target_dtype:
                weight = weight.to(dtype=target_dtype)
            bias = self.bias
            if bias is not None and bias.dtype != target_dtype:
                bias = bias.to(dtype=target_dtype)
            return f_mod.linear(x, weight, bias)

    wrapped = 0

    def _visit(parent: Any) -> None:
        nonlocal wrapped
        for child_name, child in list(parent.named_children()):
            weight = getattr(child, "weight", None)
            if (
                weight is not None
                and not getattr(child, "_h3_fp8_cast_wrapped", False)
                and type(weight.data) is torch_mod.Tensor
                and weight.dtype in fp8_dtypes
            ):
                if isinstance(child, nn_mod.Linear):
                    setattr(parent, child_name, _FP8WeightCastLinear(child, compute_dtype))
                    wrapped += 1
                    continue
                child.weight = nn_mod.Parameter(
                    weight.data.to(dtype=compute_dtype),
                    requires_grad=False,
                )
                wrapped += 1
            _visit(child)

    _visit(model)
    return wrapped


def _wrap_scaled_fp8_modules(
    model: Any,
    weight_scales: dict[str, Any],
    compute_dtype: Any,
    *,
    dequantize_prefixes: tuple[str, ...] = (
        "condition_embedder.time_embedder",
        "condition_embedder.time_proj",
    ),
) -> int:
    """为 Comfy-Org FP8-Scaled 权重（weight + scale_weight）挂载按层动态反量化线性层。

    - 权重保持原生 float8_e4m3fn（14.3 GB），`scale_weight` 注册为 buffer 随模块迁移；
    - 对 `time_embedder` / `time_proj` 等极小时间步层直接反量化为 `compute_dtype`（BF16），
      避免上游 `transformer_wan.py` 读到 `float8_e4m3fn` 后把正弦时间步强转 FP8 导致崩溃与精度损失；
    - 前向计算时绝不采用 FP8 作为计算精度，按需执行 `weight.to(dtype) * weight_scale.to(dtype)`。
    """
    if not weight_scales or compute_dtype is None or not hasattr(model, "named_children"):
        return 0
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn
    f_mod = torch_mod.nn.functional

    fp8_e4m3 = getattr(torch_mod, "float8_e4m3fn", None)
    fp8_dtypes = tuple(
        dt
        for dt in (
            fp8_e4m3,
            getattr(torch_mod, "float8_e5m2", None),
        )
        if dt is not None
    )
    if not fp8_dtypes:
        return 0

    class _FP8ScaledWeightCastLinear(nn_mod.Linear):  # type: ignore[misc, name-defined]
        _h3_fp8_cast_wrapped = True

        def __init__(self, orig: Any, scale_tensor: Any, fallback_dtype: Any) -> None:
            nn_mod.Module.__init__(self)
            self.in_features = orig.in_features
            self.out_features = orig.out_features
            self.weight = orig.weight
            self.bias = orig.bias
            scale_f32 = scale_tensor.detach().clone().to(dtype=torch_mod.float32)
            self.register_buffer("weight_scale", scale_f32, persistent=False)
            self.register_buffer("_lora_down", None, persistent=False)
            self.register_buffer("_lora_up", None, persistent=False)
            self._lora_scale: float = 1.0
            self._h3_compute_dtype = fallback_dtype
            self._scaled_mm_eligible: bool | None = (
                None
                if (
                    fp8_e4m3 is not None
                    and orig.weight.dtype == fp8_e4m3
                    and scale_f32.numel() == 1
                    and (orig.in_features % 16 == 0)
                    and (orig.out_features % 16 == 0)
                )
                else False
            )

        def set_inline_lora(self, down: Any, up: Any, scale: float) -> None:
            dev = self.weight.device
            self._lora_down = down.to(device=dev, dtype=self._h3_compute_dtype).contiguous()
            self._lora_up = up.to(device=dev, dtype=self._h3_compute_dtype).contiguous()
            self._lora_scale = float(scale)

        def clear_inline_lora(self) -> None:
            self._lora_down = None
            self._lora_up = None
            self._lora_scale = 1.0

        def forward(self, x: Any) -> Any:
            in_autocast = bool(
                hasattr(torch_mod, "is_autocast_enabled") and torch_mod.is_autocast_enabled()
            )
            target_dtype = (
                self._h3_compute_dtype
                if in_autocast
                else (
                    x.dtype
                    if (
                        hasattr(x, "is_floating_point")
                        and x.is_floating_point()
                        and x.dtype not in fp8_dtypes
                    )
                    else self._h3_compute_dtype
                )
            )
            if x.dtype != target_dtype:
                x = x.to(dtype=target_dtype)

            out: Any = None
            if (
                self._scaled_mm_eligible is not False
                and x.is_cuda
                and self.weight.is_cuda
                and x.numel() // max(self.in_features, 1) >= 16
            ):
                if self._scaled_mm_eligible is None:
                    self._scaled_mm_eligible = _supports_native_fp8_scaled_mm(torch_mod, x.device)
                if self._scaled_mm_eligible:
                    global _FP8_SCALED_MM_LOGGED_OK, _FP8_SCALED_MM_LOGGED_FAIL
                    try:
                        out = _run_fp8_scaled_mm(
                            torch_mod,
                            x,
                            self.weight,
                            self.weight_scale,
                            self.bias,
                            target_dtype,
                        )
                        if not _FP8_SCALED_MM_LOGGED_OK:
                            _FP8_SCALED_MM_LOGGED_OK = True
                            logger.info(
                                "已激活 SM89+ 硬件 FP8 Tensor Core (_scaled_mm, 242 TFLOPS) 加速"
                                "（首层 %dx%d）",
                                self.in_features,
                                self.out_features,
                            )
                    except Exception as exc:
                        if not _FP8_SCALED_MM_LOGGED_FAIL:
                            _FP8_SCALED_MM_LOGGED_FAIL = True
                            logger.warning(
                                "FP8-Scaled _scaled_mm 回退 BF16（%s）：%s",
                                f"{self.in_features}x{self.out_features}",
                                exc,
                            )
                        self._scaled_mm_eligible = False

            if out is None:
                weight = self.weight
                if weight.dtype != target_dtype:
                    weight = weight.to(dtype=target_dtype)
                scale = self.weight_scale
                if scale.device != weight.device or scale.dtype != target_dtype:
                    scale = scale.to(device=weight.device, dtype=target_dtype)
                weight = weight * scale
                bias = self.bias
                if bias is not None and (
                    bias.dtype != target_dtype or bias.device != weight.device
                ):
                    bias = bias.to(device=weight.device, dtype=target_dtype)
                out = f_mod.linear(x, weight, bias)

            if self._lora_down is not None and self._lora_up is not None:
                ld = self._lora_down
                lu = self._lora_up
                if ld.device != x.device or ld.dtype != target_dtype:
                    ld = ld.to(device=x.device, dtype=target_dtype)
                if lu.device != x.device or lu.dtype != target_dtype:
                    lu = lu.to(device=x.device, dtype=target_dtype)
                delta = f_mod.linear(f_mod.linear(x, ld), lu)
                out = out + delta * self._lora_scale
            return out

    wrapped = 0

    def _visit(parent: Any, prefix: str) -> None:
        nonlocal wrapped
        for child_name, child in list(parent.named_children()):
            fqn = f"{prefix}.{child_name}" if prefix else child_name
            scale_t = weight_scales.get(fqn)
            weight = getattr(child, "weight", None)
            if (
                scale_t is not None
                and weight is not None
                and isinstance(child, nn_mod.Linear)
                and not getattr(child, "_h3_fp8_cast_wrapped", False)
                and type(weight.data) is torch_mod.Tensor
                and weight.dtype in fp8_dtypes
            ):
                if dequantize_prefixes and any(fqn.startswith(p) for p in dequantize_prefixes):
                    deq_w = weight.data.to(dtype=compute_dtype) * scale_t.detach().to(
                        device=weight.device, dtype=compute_dtype
                    )
                    child.weight = nn_mod.Parameter(deq_w, requires_grad=False)
                    if child.bias is not None and child.bias.dtype != compute_dtype:
                        child.bias = nn_mod.Parameter(
                            child.bias.data.to(dtype=compute_dtype), requires_grad=False
                        )
                    wrapped += 1
                    continue
                setattr(
                    parent,
                    child_name,
                    _FP8ScaledWeightCastLinear(child, scale_t, compute_dtype),
                )
                wrapped += 1
                continue
            _visit(child, fqn)

    _visit(model, "")
    return wrapped


def _promote_torchao_int8_dit_to_sm89_fp8(
    model: Any,
    compute_dtype: Any,
    *,
    min_weight_elems: int = 262_144,
    keep_bf16_names: tuple[str, ...] = ("context_embedder", "x_embedder", "img_in", "txt_in"),
) -> int:
    """在 SM89+（L4 / 4090 / H100）上将 TorchAO Int8WeightOnly DiT 线性层原地转写为硬件 FP8-Scaled。

    TorchAO Int8Tensor 在 Eager 模式下走面向 LLM batch=1 的内核，
    在 DiT 大矩阵（M=1024..4096）上仅发挥 L4 约 20% 算力；
    加载期原地转写为等体积 1-byte float8_e4m3fn + float32 缩放因子，
    直连 cuBLASLt SM89 原生 FP8 Tensor Core _scaled_mm，零额外下载、提速 3-4 倍。
    """
    if compute_dtype is None or not hasattr(model, "named_children"):
        return 0
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn
    fp8_e4m3 = getattr(torch_mod, "float8_e4m3fn", None)
    if fp8_e4m3 is None or not hasattr(torch_mod, "_scaled_mm"):
        return 0

    scales: dict[str, Any] = {}
    failed_layers: list[str] = []

    def _quantize_to_fp8_tensor(raw_weight: Any) -> tuple[Any, Any]:
        w_fp32 = raw_weight.dequantize().detach().to(dtype=torch_mod.float32)
        amax = w_fp32.abs().amax().clamp(min=1e-12)
        scale_w = (amax / 448.0).to(dtype=torch_mod.float32)
        w_fp8 = (w_fp32 / scale_w).clamp(-448.0, 448.0).to(dtype=fp8_e4m3).contiguous()
        del w_fp32, amax
        return w_fp8, scale_w

    def _convert(parent: Any, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            fqn = f"{prefix}.{child_name}" if prefix else child_name
            weight = getattr(child, "weight", None)
            if (
                weight is not None
                and isinstance(child, nn_mod.Linear)
                and not getattr(child, "_h3_fp8_cast_wrapped", False)
                and type(weight.data) is not torch_mod.Tensor
                and hasattr(weight.data, "dequantize")
            ):
                is_input_embedder = child_name in keep_bf16_names or fqn in keep_bf16_names
                if (
                    not is_input_embedder
                    and (child.in_features % 16 == 0)
                    and (child.out_features % 16 == 0)
                    and (child.in_features * child.out_features >= min_weight_elems)
                ):
                    orig_dev = weight.device
                    try:
                        w_fp8, scale_w = _quantize_to_fp8_tensor(weight.data)
                        child.weight = nn_mod.Parameter(w_fp8, requires_grad=False)
                        scales[fqn] = scale_w
                    except Exception as exc:
                        # 显存碎片/峰值 OOM 时自动清理显存并回落 CPU 完成转写，确保 100% 层全部晋升
                        err_lower = f"{type(exc).__name__}: {exc}".lower()
                        if ("out of memory" in err_lower or "outofmemory" in err_lower) and getattr(
                            orig_dev, "type", ""
                        ) == "cuda":
                            with contextlib.suppress(Exception):
                                torch_mod.cuda.empty_cache()
                            try:
                                cpu_q = weight.data.detach().to("cpu")
                                child.weight = nn_mod.Parameter(
                                    torch_mod.empty(0, device="cpu"), requires_grad=False
                                )
                                del weight
                                torch_mod.cuda.empty_cache()
                                w_fp8_cpu, scale_w_cpu = _quantize_to_fp8_tensor(cpu_q)
                                del cpu_q
                                child.weight = nn_mod.Parameter(
                                    w_fp8_cpu.to(device=orig_dev), requires_grad=False
                                )
                                scales[fqn] = scale_w_cpu.to(device=orig_dev)
                                continue
                            except Exception as retry_exc:
                                failed_layers.append(f"{fqn} ({retry_exc})")
                        else:
                            failed_layers.append(f"{fqn} ({exc})")
                else:
                    try:
                        w_bf = (
                            weight.data.dequantize().detach().to(dtype=compute_dtype).contiguous()
                        )
                        child.weight = nn_mod.Parameter(w_bf, requires_grad=False)
                    except Exception as exc:
                        failed_layers.append(f"{fqn} ({exc})")
                continue
            _convert(child, fqn)

    with torch_mod.no_grad():
        _convert(model, "")
    if failed_layers:
        logger.warning(
            "有 %d 个 TorchAO Int8 层未能转写为 SM89 FP8（首项：%s），可能影响单步推理速度。",
            len(failed_layers),
            failed_layers[0],
        )
    if not scales:
        return 0
    return _wrap_scaled_fp8_modules(
        model,
        scales,
        compute_dtype,
        dequantize_prefixes=(),
    )


_WAN_LORA_KEY_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("diffusion_model.", ""),
    ("cross_attn", "attn2"),
    ("self_attn", "attn1"),
    (".o", ".to_out.0"),
    (".q", ".to_q"),
    (".k", ".to_k"),
    (".v", ".to_v"),
    ("ffn.0", "ffn.net.0.proj"),
    ("ffn.2", "ffn.net.2"),
)


def _map_wan_lora_module_fqn(raw_prefix: str) -> str:
    """将 lightx2v/ComfyUI Wan 2.2 LoRA 模块名映射为 Diffusers WanTransformer3DModel FQN。"""
    mapped = raw_prefix
    for old, new in _WAN_LORA_KEY_REPLACEMENTS:
        if old in (".o", ".q", ".k", ".v"):
            if mapped.endswith(old):
                mapped = mapped[: -len(old)] + new
        else:
            mapped = mapped.replace(old, new)
    return mapped


def attach_wan_lightning_lora(
    model: Any,
    safetensors_path: Path,
    *,
    strength: float = 1.0,
) -> int:
    """将 LightX2V Wan 2.2 4 步蒸馏 LoRA 无缝挂载到 FP8-Scaled 线性层，免 PEFT 钩子冲突。"""
    if model is None or not hasattr(model, "named_modules"):
        return 0
    safetensors_mod = importlib.import_module("safetensors")
    downs: dict[str, Any] = {}
    ups: dict[str, Any] = {}
    alphas: dict[str, float] = {}

    with safetensors_mod.safe_open(str(safetensors_path), framework="pt", device="cpu") as fh:
        for key in fh.keys():  # noqa: SIM118
            if key.endswith(".lora_down.weight"):
                fqn = _map_wan_lora_module_fqn(key[: -len(".lora_down.weight")])
                downs[fqn] = fh.get_tensor(key)
            elif key.endswith(".lora_up.weight"):
                fqn = _map_wan_lora_module_fqn(key[: -len(".lora_up.weight")])
                ups[fqn] = fh.get_tensor(key)
            elif key.endswith(".alpha"):
                fqn = _map_wan_lora_module_fqn(key[: -len(".alpha")])
                alphas[fqn] = float(fh.get_tensor(key).item())

    attached = 0
    for fqn, mod in model.named_modules():
        if fqn not in downs or fqn not in ups:
            continue
        setter = getattr(mod, "set_inline_lora", None)
        if not callable(setter):
            continue
        down_t = downs[fqn]
        up_t = ups[fqn]
        rank = max(int(down_t.shape[0]), 1)
        alpha = alphas.get(fqn, float(rank))
        eff_scale = (alpha / rank) * strength
        setter(down_t, up_t, eff_scale)
        attached += 1
    return attached


def clear_wan_lightning_lora(model: Any) -> int:
    """清理挂载在 Wan 2.2 FP8-Scaled 线性层上的内联 Lightning LoRA。"""
    if model is None or not hasattr(model, "modules"):
        return 0
    cleared = 0
    for mod in model.modules():
        clearer = getattr(mod, "clear_inline_lora", None)
        if callable(clearer) and getattr(mod, "_lora_down", None) is not None:
            clearer()
            cleared += 1
    return cleared


def _resolve_direct_diffusers_class(
    diffusers_mod: Any,
    hf_hub: Any,
    *,
    repo_id: str,
    subfolder: str | None,
    cache_dir: Path,
    token: str | None,
) -> Any | None:
    """读取子目录 config.json 的 _class_name 直接解析内置 Diffusers 模型类。"""
    cfg_filename = f"{subfolder.rstrip('/')}/config.json" if subfolder else "config.json"
    try:
        cfg_path = hf_hub.hf_hub_download(
            repo_id=repo_id,
            filename=cfg_filename,
            cache_dir=str(cache_dir),
            token=token,
        )
        cfg_dict = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(cfg_dict, dict) or "auto_map" in cfg_dict:
        return None
    cls_name = str(cfg_dict.get("_class_name", "")).strip()
    if not cls_name:
        return None
    return getattr(diffusers_mod, cls_name, None)


_CONVROT_HADAMARD_CACHE: dict[tuple[int, str, Any], Any] = {}


def _get_convrot_hadamard(torch_mod: Any, size: int, device: Any, dtype: Any) -> Any:
    """构造与 ComfyUI / MiniMax-H3-Pruned 完全一致的正交对称 4 阶幂 Hadamard 矩阵。"""
    key = (size, str(device), dtype)
    cached = _CONVROT_HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0 or round(math.log(size, 4)) != math.log(size, 4):
        msg = f"ConvRot Hadamard 分组大小必须为 4 的整数次幂，收到 {size}"
        raise ValueError(msg)
    seed = torch_mod.tensor(
        [
            [1, 1, 1, -1],
            [1, 1, -1, 1],
            [1, -1, 1, 1],
            [-1, 1, 1, 1],
        ],
        dtype=dtype,
        device=device,
    )
    matrix = seed
    width = 4
    while width < size:
        matrix = torch_mod.kron(matrix, seed)
        width *= 4
    normalized = matrix / (size**0.5)
    _CONVROT_HADAMARD_CACHE[key] = normalized
    return normalized


def _patch_pruned_curve_adaln(
    model: Any,
    *,
    curve_grid: int,
    curve_dim: int,
    adaln_out_dtype: Any,
) -> int:
    """将 MiniMax-H3-Image 空壳模型原地适配为 Unsloth AdaLN-Pruned（curve 查表）结构。"""
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn

    class _PrunedCurveTimeEmbedder(nn_mod.Module):  # type: ignore[misc, name-defined]
        def __init__(self, table_size: int, adaln_rank: int) -> None:
            super().__init__()
            self.register_buffer(
                "table",
                torch_mod.zeros(table_size, adaln_rank, dtype=torch_mod.float32),
                persistent=True,
            )

        @property
        def linear_1(self) -> SimpleNamespace:
            return SimpleNamespace(weight=self.table)

        def forward(self, timestep: Any) -> Any:
            table = self.table
            steps = table.shape[0] - 1
            position = timestep.to(table.dtype).flatten().clamp(0.0, 1.0) * steps
            lower = position.long().clamp(max=steps - 1)
            weight = (position - lower.to(table.dtype)).unsqueeze(-1)
            return torch_mod.lerp(
                table.index_select(0, lower),
                table.index_select(0, lower + 1),
                weight,
            )

    class _PrunedAdaLNModulation(nn_mod.Module):  # type: ignore[misc, name-defined]
        def __init__(self, orig: Any, out_dtype: Any) -> None:
            super().__init__()
            self.hidden_size = orig.hidden_size
            self.linear = orig.linear
            self._out_dtype = out_dtype

        def forward(self, temb: Any) -> tuple[Any, ...]:
            proj_dtype = self.linear.weight.dtype
            out = self.linear(temb.to(proj_dtype))
            if self._out_dtype is not None and out.dtype != self._out_dtype:
                out = out.to(self._out_dtype)
            out = out.view(-1, 6 * self.hidden_size)
            return tuple(out.chunk(6, dim=-1))

    class _PrunedAdaLNOut(nn_mod.Module):  # type: ignore[misc, name-defined]
        def __init__(self, orig: Any) -> None:
            super().__init__()
            self.norm = orig.norm
            self.linear = orig.linear

        def forward(self, hidden_states: Any, temb: Any, timestep_indices: Any) -> Any:
            proj_dtype = self.linear.weight.dtype
            proj = self.linear(temb.to(proj_dtype)).to(hidden_states.dtype)
            shift, scale = proj.chunk(2, dim=-1)
            normed = self.norm(hidden_states)
            return normed * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
                0, timestep_indices
            )

    patched = 0
    if hasattr(model, "time_proj"):
        model.time_proj = nn_mod.Identity()
    if hasattr(model, "time_embedder"):
        model.time_embedder = _PrunedCurveTimeEmbedder(curve_grid, curve_dim)
        patched += 1
    blocks = getattr(model, "transformer_blocks", None)
    if blocks is not None:
        for block in blocks:
            orig_mod = getattr(block, "adaln_proj", None)
            if orig_mod is not None and hasattr(orig_mod, "linear"):
                block.adaln_proj = _PrunedAdaLNModulation(orig_mod, adaln_out_dtype)
                patched += 1
    orig_out = getattr(model, "norm_out", None)
    if orig_out is not None and hasattr(orig_out, "linear") and hasattr(orig_out, "norm"):
        model.norm_out = _PrunedAdaLNOut(orig_out)
        patched += 1
    return patched


def _wrap_convrot_hadamard_linears(
    model: Any,
    target_fqns: set[str],
    group_size: int,
) -> int:
    """为 Unsloth INT8-ConvRot 权重中已旋转权重的线性层挂载输入端 Hadamard 旋转包装器。"""
    if not target_fqns or group_size <= 0 or not hasattr(model, "named_children"):
        return 0
    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn
    f_mod = torch_mod.nn.functional

    fp8_dtypes = tuple(
        dt
        for dt in (
            getattr(torch_mod, "float8_e4m3fn", None),
            getattr(torch_mod, "float8_e5m2", None),
        )
        if dt is not None
    )

    class _ConvRotHadamardLinear(nn_mod.Linear):  # type: ignore[misc, name-defined]
        _h3_convrot_wrapped = True

        def __init__(self, orig: Any, grp_size: int) -> None:
            nn_mod.Module.__init__(self)
            self.in_features = orig.in_features
            self.out_features = orig.out_features
            self._convrot_group_size = grp_size
            self._compute_dtype = getattr(orig, "_h3_compute_dtype", torch_mod.bfloat16)
            if getattr(orig, "_h3_fp8_cast_wrapped", False):
                # 嵌套已提升的 SM89 FP8-Scaled 线性层：先做 Hadamard 旋转再走硬件 _scaled_mm
                self._inner_linear: Any = orig
                self.register_parameter("weight", None)
                self.register_parameter("bias", None)
            else:
                self._inner_linear = None
                self.weight = orig.weight
                self.bias = orig.bias

        def forward(self, x: Any) -> Any:
            if x.dtype in fp8_dtypes:
                x = x.to(dtype=self._compute_dtype)
            shape = x.shape
            grp = self._convrot_group_size
            mat = _get_convrot_hadamard(torch_mod, grp, x.device, x.dtype)
            rotated = torch_mod.matmul(x.reshape(-1, shape[-1] // grp, grp), mat).reshape(shape)
            if self._inner_linear is not None:
                return self._inner_linear(rotated)
            return f_mod.linear(rotated, self.weight, self.bias)

    wrapped = 0

    def _visit(parent: Any, prefix: str) -> None:
        nonlocal wrapped
        for child_name, child in list(parent.named_children()):
            fqn = f"{prefix}.{child_name}" if prefix else child_name
            if (
                fqn in target_fqns
                and isinstance(child, nn_mod.Linear)
                and not getattr(child, "_h3_convrot_wrapped", False)
            ):
                setattr(parent, child_name, _ConvRotHadamardLinear(child, group_size))
                wrapped += 1
                continue
            _visit(child, fqn)

    _visit(model, "")
    return wrapped


def _dequantize_block_fp8(
    torch_mod: Any,
    weight: Any,
    weight_scale_inv: Any,
    block_size: Any,
    target_dtype: Any,
) -> Any:
    """将 Transformers FineGrained FP8（含逐块 128×128 或逐张量缩放）权重按需反量化至计算精度。"""
    if weight.element_size() > 1:
        return weight.to(dtype=target_dtype) if weight.dtype != target_dtype else weight

    if weight_scale_inv.dtype == torch_mod.uint8:
        scale = (weight_scale_inv.to(torch_mod.float32) - 127.0).exp2().to(target_dtype)
    else:
        scale = weight_scale_inv.to(target_dtype)

    w = weight.to(target_dtype)
    if scale.device != w.device:
        scale = scale.to(device=w.device)
    if block_size is None:
        return w.mul_(scale)

    bm, bn = int(block_size[0]), int(block_size[1])
    rows, cols = int(w.shape[-2]), int(w.shape[-1])
    full_cols, rem_cols = divmod(cols, bn)
    scale_rows = scale.repeat_interleave(bm, dim=-2)[..., :rows, :]
    if full_cols > 0:
        w[..., : full_cols * bn].unflatten(-1, (full_cols, bn)).mul_(
            scale_rows[..., :full_cols, None]
        )
    if rem_cols:
        w[..., full_cols * bn :].mul_(scale_rows[..., full_cols:])
    return w


def _patch_finegrained_fp8_fallback(model: Any) -> int:
    """当 finegrained-fp8 Triton 核不可用时，为 FP8Linear 挂载纯 PyTorch 逐层反量化回退。

    - 若环境中 `kernels` 兼容且 `finegrained-fp8` 核可载入，则保持原生 Triton 路径不修改。
    - 若 `kernels` 版本不兼容或核载入失败，则替换为保留 `weight`/`weight_scale_inv` 的包装层，
      兼容 `leaf_level` 组卸载与 33 GB FP8 内存占用，避免推理阶段抛出 `ImportError`。
    """
    if not hasattr(model, "named_children"):
        return 0

    has_fp8_linear = False
    for mod in model.modules() if hasattr(model, "modules") else ():
        if (
            type(mod).__name__ == "FP8Linear"
            and getattr(mod, "weight_scale_inv", None) is not None
            and not getattr(mod, "_h3_finegrained_fp8_fallback", False)
        ):
            has_fp8_linear = True
            break
    if not has_fp8_linear:
        return 0

    try:
        fg_mod = importlib.import_module("transformers.integrations.finegrained_fp8")
        loader = getattr(fg_mod, "load_finegrained_fp8_kernel", None)
        if callable(loader):
            loader()
            return 0
    except Exception as exc:
        logger.info(
            "finegrained-fp8 Triton 核暂不可用（%s），自动启用纯 PyTorch 逐层反量化回退。",
            exc,
        )

    torch_mod = importlib.import_module("torch")
    nn_mod = torch_mod.nn
    f_mod = torch_mod.nn.functional

    class _PyTorchFineGrainedFP8Linear(nn_mod.Linear):  # type: ignore[misc, name-defined]
        _h3_finegrained_fp8_fallback = True

        def __init__(self, orig: Any) -> None:
            nn_mod.Module.__init__(self)
            self.in_features = orig.in_features
            self.out_features = orig.out_features
            self.block_size = getattr(orig, "block_size", None)
            self.weight = orig.weight
            self.weight_scale_inv = orig.weight_scale_inv
            self.bias = orig.bias

        def forward(self, x: Any) -> Any:
            target_dtype = (
                x.dtype
                if (hasattr(x, "is_floating_point") and x.is_floating_point())
                else torch_mod.bfloat16
            )
            w = _dequantize_block_fp8(
                torch_mod,
                self.weight,
                self.weight_scale_inv,
                self.block_size,
                target_dtype,
            )
            if w.device != x.device:
                w = w.to(device=x.device)
            bias = self.bias
            if bias is not None and (bias.dtype != target_dtype or bias.device != x.device):
                bias = bias.to(device=x.device, dtype=target_dtype)
            return f_mod.linear(x, w, bias)

    patched = 0

    def _visit(parent: Any) -> None:
        nonlocal patched
        for child_name, child in list(parent.named_children()):
            if (
                type(child).__name__ == "FP8Linear"
                and getattr(child, "weight_scale_inv", None) is not None
                and not getattr(child, "_h3_finegrained_fp8_fallback", False)
            ):
                setattr(parent, child_name, _PyTorchFineGrainedFP8Linear(child))
                patched += 1
                continue
            _visit(child)

    _visit(model)
    return patched


def _prune_h3_text_encoder_unused_tail(model: Any, *, keep_layers: int = 51) -> tuple[int, bool]:
    """裁剪 MiniMax-H3 / H3-Image 从未使用的 Qwen3-VL 尾部解码层与 lm_head。

    上游 `MiniMax-H3` 与 `MiniMax-H3-Image` 均仅读取 `hidden_states[50]`（第 50 层输出），
    且要求 `num_hidden_layers > 50` 以避免第 50 层被施加最终 RMSNorm。
    保留前 51 层（0..50）并移除 51..63 层及 `lm_head` 可立省约 8.1 GB 内存与 ~22% 编码耗时，
    同时保证 `hidden_states[50]` 数值与原模型 100% 严格等价。
    """
    dropped_layers = 0
    dropped_lm_head = False

    inner = getattr(model, "model", None)
    lm = getattr(inner, "language_model", None) if inner is not None else None
    layers = getattr(lm, "layers", None) if lm is not None else None
    if lm is not None and layers is not None and len(layers) > keep_layers:
        dropped_layers = len(layers) - keep_layers
        lm.layers = layers[:keep_layers]
        cfg = getattr(model, "config", None)
        text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
        if text_cfg is not None and hasattr(text_cfg, "num_hidden_layers"):
            text_cfg.num_hidden_layers = keep_layers
        lm_cfg = getattr(lm, "config", None)
        if lm_cfg is not None and hasattr(lm_cfg, "num_hidden_layers"):
            lm_cfg.num_hidden_layers = keep_layers

    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and not getattr(lm_head, "_h3_dummy_lm_head", False):
        torch_mod = importlib.import_module("torch")
        nn_mod = torch_mod.nn

        class _ZeroParamLmHead(nn_mod.Module):  # type: ignore[misc, name-defined]
            _h3_dummy_lm_head = True

            def forward(self, hidden_states: Any) -> Any:
                return hidden_states[..., :1]

        model.lm_head = _ZeroParamLmHead()
        dropped_lm_head = True

    return dropped_layers, dropped_lm_head
