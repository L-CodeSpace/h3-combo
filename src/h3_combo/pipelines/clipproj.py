from __future__ import annotations

import contextlib
import importlib
import logging
from pathlib import Path
from typing import Any

from h3_combo.acceleration import H3TextEncoderMode

logger = logging.getLogger(__name__)

# 上游 NicoLab28/ClipProj-MiniMax-H3 v3.1-mlp 官方权重（支持图文双模态投影至 32B 第 50 层空间）
CLIPPROJ_REPO_ID = "NicoLab28/ClipProj-MiniMax-H3"
CLIPPROJ_8B_FILE = "mmh3-8b-ClipProj-v3.1-mlp.safetensors"
CLIPPROJ_8B_SIZE_GB = 0.6
CLIPPROJ_4B_FILE = "mmh3-4b-ClipProj-v3.1-mlp.safetensors"
CLIPPROJ_4B_SIZE_GB = 0.5
QWEN3_VL_4B_REPO_ID = "Qwen/Qwen3-VL-4B-Instruct-FP8"
QWEN3_VL_4B_FALLBACK_REPO_ID = "Qwen/Qwen3-VL-4B-Instruct"
QWEN3_VL_4B_SIZE_GB = 4.6

# MiniMax-H3 / H3-Image Diffusers 编码步骤固定读取 outputs.hidden_states[50]
H3_TARGET_HIDDEN_LAYER = 50
H3_REQUIRED_NUM_LAYERS = 51


def clipproj_weight_file_for_mode(mode: H3TextEncoderMode) -> tuple[str, float]:
    """返回指定 ClipProj 模式对应的投影层 safetensors 文件名及估算体积（GB）。"""
    if mode == H3TextEncoderMode.CLIPPROJ_4B:
        return CLIPPROJ_4B_FILE, CLIPPROJ_4B_SIZE_GB
    return CLIPPROJ_8B_FILE, CLIPPROJ_8B_SIZE_GB


def load_clipproj_safetensors(path: Path) -> dict[str, Any]:
    """读取 ClipProj safetensors 权重与 __metadata__（含 tap 层号）。"""
    safetensors_mod = importlib.import_module("safetensors")
    tensors: dict[str, Any] = {}
    metadata: dict[str, str] = {}
    with safetensors_mod.safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        for key in handle.keys():  # noqa: SIM118
            tensors[key] = handle.get_tensor(key)

    tap_raw = metadata.get("tap", "24")
    try:
        tap_layer = int(tap_raw)
    except ValueError:
        tap_layer = 24

    for req_key in ("mean_in", "std_in", "mean_out", "std_out"):
        if req_key not in tensors:
            msg = f"ClipProj 权重文件 {path.name} 缺少必要张量 '{req_key}'。"
            raise ValueError(msg)

    return {
        "tensors": tensors,
        "metadata": metadata,
        "tap_layer": tap_layer,
    }


def build_clipproj_mlp(
    tensors: dict[str, Any],
    *,
    torch_mod: Any,
) -> Any | None:
    """按 nicolab28/ComfyUI-ClipProj 规范重构残差 MLP（Linear -> GELU -> Linear）。"""
    layer_indices = sorted(
        {
            int(k.split(".")[1])
            for k in tensors
            if k.startswith("mlp.") and k.endswith(".weight") and k.split(".")[1].isdigit()
        }
    )
    if not layer_indices:
        return None

    nn_mod = torch_mod.nn
    modules: list[Any] = []
    for pos, idx in enumerate(layer_indices):
        w = tensors[f"mlp.{idx}.weight"]
        b = tensors.get(f"mlp.{idx}.bias")
        out_features, in_features = int(w.shape[0]), int(w.shape[1])
        linear = nn_mod.Linear(
            in_features,
            out_features,
            bias=b is not None,
            dtype=w.dtype,
        )
        with torch_mod.no_grad():
            linear.weight.copy_(w)
            if b is not None and linear.bias is not None:
                linear.bias.copy_(b.to(dtype=w.dtype))
        modules.append(linear)
        if pos < len(layer_indices) - 1:
            modules.append(nn_mod.GELU())
    mlp = nn_mod.Sequential(*modules)
    mlp.requires_grad_(False)
    return mlp


def project_clipproj_hidden_state(
    h: Any,
    *,
    mean_in: Any,
    std_in: Any,
    mean_out: Any,
    std_out: Any,
    w_linear: Any | None = None,
    mlp: Any | None = None,
    sink_out: Any | None = None,
    output_dtype: Any | None = None,
) -> Any:
    """执行与 ComfyUI-ClipProj 严格逐位等价的隐藏状态投影计算。

    计算流程：
    1. `xn = (h.float() - mean_in) / std_in`
    2. `yn = xn @ W`（若存在线性矩阵 `W`）
    3. 若存在 MLP：`mlp_out = mlp(xn.to(mlp_dtype)).float()`，`yn = mlp_out` 或 `yn + mlp_out`
    4. `cond = yn * std_out + mean_out`
    5. 若存在 `sink_out` 且序列非空：将第 0 号 BOS token 覆写为 `sink_out`
    6. 转回目标精度（如 `bfloat16`）
    """
    dev = h.device
    mi = mean_in.to(device=dev, dtype=mean_in.dtype)
    si = std_in.to(device=dev, dtype=std_in.dtype)
    mo = mean_out.to(device=dev, dtype=mean_out.dtype)
    so = std_out.to(device=dev, dtype=std_out.dtype)

    xn = (h.float() - mi) / si
    yn: Any | None = None
    if w_linear is not None:
        yn = xn @ w_linear.to(device=dev, dtype=xn.dtype)
    if mlp is not None:
        first_param = next(mlp.parameters())
        if first_param.device != dev:
            mlp.to(device=dev)
        mlp_dtype = first_param.dtype
        mlp_out = mlp(xn.to(dtype=mlp_dtype)).float()
        yn = mlp_out if yn is None else (yn + mlp_out)
    if yn is None:
        msg = "ClipProj 权重既不包含线性投影矩阵 W 也不包含 MLP 层。"
        raise ValueError(msg)

    cond = yn * so + mo
    if sink_out is not None and cond.ndim >= 2 and int(cond.shape[1]) > 0:
        cond = cond.clone()
        cond[:, 0] = sink_out.to(device=dev, dtype=cond.dtype)

    target_dtype = output_dtype if output_dtype is not None else h.dtype
    return cond.to(dtype=target_dtype)


class _TextConfigProxy:
    """轻量只读代理：向 Diffusers 汇报 num_hidden_layers=51 而不篡改共享 8B 编码器原始配置。"""

    def __init__(self, wrapped: Any, *, num_hidden_layers: int = H3_REQUIRED_NUM_LAYERS) -> None:
        self._wrapped = wrapped
        self.num_hidden_layers = num_hidden_layers

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _ModelConfigProxy:
    """顶层 config 代理，仅覆写 text_config.num_hidden_layers。"""

    def __init__(self, wrapped: Any, *, num_hidden_layers: int = H3_REQUIRED_NUM_LAYERS) -> None:
        self._wrapped = wrapped
        inner_text = getattr(wrapped, "text_config", wrapped)
        self.text_config = _TextConfigProxy(inner_text, num_hidden_layers=num_hidden_layers)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _ClipProjHiddenStatesProxy:
    """模拟 transformers hidden_states 元组，确保索引 [50] 与 [-1] 均返回投影后 5120 维张量。"""

    def __init__(
        self,
        projected: Any,
        *,
        target_layer: int = H3_TARGET_HIDDEN_LAYER,
    ) -> None:
        self._projected = projected
        self._length = target_layer + 1

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Any:
        norm_idx = idx if idx >= 0 else self._length + idx
        if norm_idx < 0 or norm_idx >= self._length:
            raise IndexError(idx)
        return self._projected


class _ClipProjModelOutput:
    """兼容 Diffusers MiniMax-H3 TextEncoderStep 的返回值封装。"""

    def __init__(
        self,
        projected: Any,
        *,
        base_output: Any = None,
        target_layer: int = H3_TARGET_HIDDEN_LAYER,
    ) -> None:
        self.hidden_states = _ClipProjHiddenStatesProxy(projected, target_layer=target_layer)
        self.last_hidden_state = projected
        self._base_output = base_output

    def __getattr__(self, name: str) -> Any:
        if self._base_output is not None:
            return getattr(self._base_output, name)
        raise AttributeError(name)


class _ClipProjSubModelProxy:
    """兼容 diffusers 旧版 `text_encoder.model(...)` 调用路径的轻量代理。"""

    def __init__(self, parent: Any) -> None:
        self._parent = parent

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._parent._run_projected_forward(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        base = self._parent._modules.get("base_encoder")
        inner = getattr(base, "model", None) if base is not None else None
        if inner is not None:
            return getattr(inner, name)
        raise AttributeError(name)


def create_clipproj_h3_text_encoder(
    base_encoder: Any,
    proj_path: Path,
    *,
    mode: H3TextEncoderMode,
    output_dtype: Any,
    shared_with_qwen: bool = False,
) -> Any:
    """创建包装 Qwen3-VL-8B/4B + ClipProj MLP 的 torch.nn.Module，无缝接入 MiniMax-H3 流水线。"""
    torch_mod = importlib.import_module("torch")
    loaded = load_clipproj_safetensors(proj_path)
    tensors: dict[str, Any] = loaded["tensors"]
    tap_layer = int(loaded["tap_layer"])
    mlp = build_clipproj_mlp(tensors, torch_mod=torch_mod)

    # 提前抽出小缓冲并清空原始 tensors 字典，避免 604 MB mlp 原始权重滞留在闭包中
    mean_in_f32 = tensors["mean_in"].float()
    std_in_f32 = tensors["std_in"].float()
    mean_out_f32 = tensors["mean_out"].float()
    std_out_f32 = tensors["std_out"].float()
    w_raw = tensors.get("W")
    w_linear_f32 = w_raw.float() if w_raw is not None else None
    sink_raw = tensors.get("sink_out")
    sink_out_f32 = sink_raw.float() if sink_raw is not None else None
    tensors.clear()
    loaded.clear()
    del tensors, loaded, w_raw, sink_raw

    class _ClipProjH3TextEncoder(torch_mod.nn.Module):  # type: ignore[misc, name-defined]
        _is_clipproj_h3_encoder = True
        mean_in: Any
        std_in: Any
        mean_out: Any
        std_out: Any
        w_linear: Any | None
        sink_out: Any | None

        def __init__(self) -> None:
            super().__init__()
            self.base_encoder = base_encoder
            self.clipproj_mode = mode
            self.tap_layer = tap_layer
            self.shared_with_qwen = shared_with_qwen
            self.proj_path = proj_path
            self._output_dtype = output_dtype
            self._config_proxy = _ModelConfigProxy(
                getattr(base_encoder, "config", None),
                num_hidden_layers=H3_REQUIRED_NUM_LAYERS,
            )

            self.register_buffer("mean_in", mean_in_f32, persistent=False)
            self.register_buffer("std_in", std_in_f32, persistent=False)
            self.register_buffer("mean_out", mean_out_f32, persistent=False)
            self.register_buffer("std_out", std_out_f32, persistent=False)
            self.register_buffer("w_linear", w_linear_f32, persistent=False)
            self.register_buffer("sink_out", sink_out_f32, persistent=False)
            self.mlp = mlp
            self._sub_model_proxy = _ClipProjSubModelProxy(self)
            # 保留只读 CPU 影子引用：上卡时异步 H2D，下卡时零 D2H 瞬切回 CPU 并立刻归还显存
            self._base_cpu_refs: list[tuple[Any, str, bool, Any]] = []
            self._proj_cpu_refs: list[tuple[Any, str, bool, Any]] = []
            self._buf_cpu_refs: dict[str, Any] = {}
            self.requires_grad_(False)

        @property
        def model(self) -> _ClipProjSubModelProxy:
            """兼容 diffusers minimax_h3_image 直接调用 `text_encoder.model(...)` 的路径。"""
            return self._sub_model_proxy

        @property
        def config(self) -> _ModelConfigProxy:
            return self._config_proxy

        @property
        def dtype(self) -> Any:
            return self._output_dtype

        @property
        def device(self) -> Any:
            base = self._modules.get("base_encoder")
            if base is not None:
                # 优先取 language_model 词嵌入所在设备，规避 visual 留在 CPU 时 device 错报
                lm = getattr(getattr(base, "model", None), "language_model", None)
                if lm is not None:
                    embed = getattr(lm, "embed_tokens", None)
                    if embed is not None and hasattr(embed, "weight"):
                        return embed.weight.device
                try:
                    return next(base.parameters()).device
                except StopIteration:
                    pass
            return self.mean_in.device

        def _snapshot_module_cpu_refs(self, mod: Any) -> list[tuple[Any, str, bool, Any]]:
            refs: list[tuple[Any, str, bool, Any]] = []
            for sub in mod.modules():
                for p_name, param in list(sub._parameters.items()):
                    if param is not None and getattr(param.device, "type", "") == "cpu":
                        refs.append((sub, p_name, True, param))
                for b_name, buf in list(sub._buffers.items()):
                    if buf is not None and getattr(buf.device, "type", "") == "cpu":
                        refs.append((sub, b_name, False, buf))
            return refs

        @staticmethod
        def _move_refs_to_device(
            refs: list[tuple[Any, str, bool, Any]],
            target_device: str | Any,
            *,
            non_blocking: bool,
        ) -> None:
            for sub, attr_name, is_param, cpu_t in refs:
                if is_param:
                    gpu_data = cpu_t.data.to(target_device, non_blocking=non_blocking)
                    sub._parameters[attr_name] = torch_mod.nn.Parameter(
                        gpu_data, requires_grad=False
                    )
                else:
                    sub._buffers[attr_name] = cpu_t.detach().to(
                        target_device, non_blocking=non_blocking
                    )

        @staticmethod
        def _restore_refs_to_cpu(refs: list[tuple[Any, str, bool, Any]]) -> None:
            for sub, attr_name, is_param, cpu_t in refs:
                if is_param:
                    sub._parameters[attr_name] = cpu_t
                else:
                    sub._buffers[attr_name] = cpu_t

        def move_to_device(self, target_device: str | Any) -> None:
            """迁移底座编码器与投影层至目标设备（受 Accelerate 钩子管理时跳过底座）。

            - 迁入 CUDA：先缓存原始只读 CPU 影子引用，再以 non_blocking=True 异步 H2D；
            - 迁回 CPU：直接恢复原始 CPU 影子引用，零 D2H 写回（9.3 GB 卸载降至 ~0.05s）。
            """
            dev_str = str(target_device).lower()
            is_cuda_target = dev_str.startswith("cuda")
            is_cpu_target = dev_str == "cpu"
            base = self._modules.get("base_encoder")
            can_move_base = base is not None and not hasattr(base, "_hf_hook")

            if is_cuda_target:
                use_nb = bool(torch_mod.cuda.is_available())
                if can_move_base:
                    if not self._base_cpu_refs:
                        self._base_cpu_refs = self._snapshot_module_cpu_refs(base)
                    if self._base_cpu_refs:
                        self._move_refs_to_device(
                            self._base_cpu_refs, target_device, non_blocking=use_nb
                        )
                    elif hasattr(base, "to"):
                        base.to(target_device)

                if self.mlp is not None:
                    if not self._proj_cpu_refs:
                        self._proj_cpu_refs = self._snapshot_module_cpu_refs(self.mlp)
                    if self._proj_cpu_refs:
                        self._move_refs_to_device(
                            self._proj_cpu_refs, target_device, non_blocking=use_nb
                        )
                    else:
                        self.mlp.to(target_device)

                for buf_name in (
                    "mean_in",
                    "std_in",
                    "mean_out",
                    "std_out",
                    "w_linear",
                    "sink_out",
                ):
                    cur_b = getattr(self, buf_name, None)
                    if cur_b is None:
                        continue
                    if (
                        buf_name not in self._buf_cpu_refs
                        and getattr(cur_b.device, "type", "") == "cpu"
                    ):
                        self._buf_cpu_refs[buf_name] = cur_b
                    setattr(self, buf_name, cur_b.to(target_device, non_blocking=use_nb))

                if use_nb:
                    with contextlib.suppress(Exception):
                        torch_mod.cuda.synchronize()
                return

            if is_cpu_target:
                if can_move_base:
                    if self._base_cpu_refs:
                        self._restore_refs_to_cpu(self._base_cpu_refs)
                    elif hasattr(base, "to"):
                        base.to("cpu")
                if self.mlp is not None:
                    if self._proj_cpu_refs:
                        self._restore_refs_to_cpu(self._proj_cpu_refs)
                    else:
                        self.mlp.to("cpu")
                for buf_name in (
                    "mean_in",
                    "std_in",
                    "mean_out",
                    "std_out",
                    "w_linear",
                    "sink_out",
                ):
                    cpu_b = self._buf_cpu_refs.get(buf_name)
                    if cpu_b is not None:
                        setattr(self, buf_name, cpu_b)
                    else:
                        cur_b = getattr(self, buf_name, None)
                        if cur_b is not None:
                            setattr(self, buf_name, cur_b.to("cpu"))
                return

            if can_move_base and hasattr(base, "to"):
                base.to(target_device)
            self.mean_in = self.mean_in.to(target_device)
            self.std_in = self.std_in.to(target_device)
            self.mean_out = self.mean_out.to(target_device)
            self.std_out = self.std_out.to(target_device)
            if self.w_linear is not None:
                self.w_linear = self.w_linear.to(target_device)
            if self.sink_out is not None:
                self.sink_out = self.sink_out.to(target_device)
            if self.mlp is not None:
                self.mlp.to(target_device)

        def detach_shared_base(self) -> None:
            """在释放包装器前解绑与 Qwen-Image 2.1 共享的底座引用，避免误毁对方权重。"""
            self._base_cpu_refs.clear()
            self._modules.pop("base_encoder", None)

        def _run_projected_forward(self, *args: Any, **kwargs: Any) -> _ClipProjModelOutput:
            base = self._modules.get("base_encoder")
            if base is None:
                msg = "ClipProjH3TextEncoder 底座编码器已被解绑，无法执行前向编码。"
                raise RuntimeError(msg)
            fwd_kwargs = dict(kwargs)
            fwd_kwargs["output_hidden_states"] = True
            fwd_kwargs.setdefault("use_cache", False)
            # 优先直接调用 Qwen3VLModel（base.model）以跳过未使用的 lm_head，同时兼容
            # diffusers 旧版 `text_encoder.model(...)` 与新版 `text_encoder(..., logits_to_keep=1)`
            inner_model = getattr(base, "model", None)
            if callable(inner_model):
                fwd_kwargs.pop("logits_to_keep", None)
                base_out = inner_model(*args, **fwd_kwargs)
            else:
                base_out = base(*args, **fwd_kwargs)
            hidden_states = getattr(base_out, "hidden_states", None)
            if not hidden_states:
                msg = "底座 Qwen3-VL 编码器未返回 hidden_states，无法执行 ClipProj 投影。"
                raise RuntimeError(msg)
            idx = self.tap_layer if 0 <= self.tap_layer < len(hidden_states) else -1
            h = hidden_states[idx]
            projected = project_clipproj_hidden_state(
                h,
                mean_in=self.mean_in,
                std_in=self.std_in,
                mean_out=self.mean_out,
                std_out=self.std_out,
                w_linear=self.w_linear,
                mlp=self.mlp,
                sink_out=self.sink_out,
                output_dtype=self._output_dtype,
            )
            return _ClipProjModelOutput(
                projected,
                base_output=base_out,
                target_layer=H3_TARGET_HIDDEN_LAYER,
            )

        def forward(self, *args: Any, **kwargs: Any) -> _ClipProjModelOutput:
            return self._run_projected_forward(*args, **kwargs)

    wrapper = _ClipProjH3TextEncoder()
    logger.info(
        "已装配 ClipProj H3 轻量编码器（mode=%s，tap=%d，mlp=%s，共享Qwen8B=%s）",
        mode.value,
        tap_layer,
        mlp is not None,
        shared_with_qwen,
    )
    return wrapper


def is_clipproj_encoder(mod: Any) -> bool:
    """判断给定文本编码器句柄是否为 ClipProj 轻量化投影包装器。"""
    return bool(getattr(mod, "_is_clipproj_h3_encoder", False))
