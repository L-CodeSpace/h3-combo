"""Tela 创作与组合测试共用的 Linux 发行包及固定版本模型（含 pi-H3 1.5 双模式与 Ideogram 4.6）。"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

VERSION = "0.6.3"
SLERP_RELEASE = "tela-slerp-v0.6.1-1"
SLERP_SHA256 = "df11f775ceaac9791013b79fa930b7e832bdb04cc0b07fab7bc9c9d2044ef148"
ARCHIVES = {
    "cu128": "d96497dcbb8c9d11392de5737e4914a652366796f8f5e2db6816a799f9eef363",
    "cu134": "a649931eaaf68bf9c1e70bc02c8d792a72a076d38955d011eb9cdcb58247ca76",
}


def make_byte_progress_class(
    publish: Callable[[str, float, float, float], None],
    min_interval_s: float,
) -> type[Any]:
    """轻量 Hub 下载进度适配器，回传文件名、已下载字节、总字节和墙钟秒数。"""

    class _ByteTqdm:
        def __init__(
            self,
            iterable: Any = None,
            *args: Any,
            desc: str | None = None,
            total: float | None = None,
            initial: float = 0.0,
            unit: str = "B",
            disable: bool = False,
            **kwargs: Any,
        ) -> None:
            del args, kwargs
            self._iterable = iterable
            self.desc = str(desc or "").strip()
            self.total = float(total) if total is not None else 0.0
            self.n = float(initial or 0.0)
            self.unit = str(unit or "B")
            self.disable = bool(disable)
            self._start_ts = time.monotonic()
            self._last_emit = 0.0
            if not self.disable and self.total > 0 and self.unit == "B":
                self._emit(force=True)

        def __iter__(self) -> Any:
            if self._iterable is None:
                return iter(())
            for item in self._iterable:
                yield item
                self.update(1)

        def __enter__(self) -> _ByteTqdm:
            return self

        def __exit__(self, *exc_info: Any) -> None:
            self.close()

        def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
            if desc is not None:
                self.desc = str(desc).strip()
            if refresh:
                self._emit(force=False)

        def update(self, n: float = 1) -> None:
            self.n += float(n or 0)
            self._emit(force=False)

        def close(self) -> None:
            self._emit(force=True)

        def _emit(self, *, force: bool) -> None:
            if self.disable or self.total <= 0 or self.unit != "B":
                return
            now = time.monotonic()
            if not force and (now - self._last_emit) < min_interval_s:
                return
            self._last_emit = now
            publish(self.desc, self.n, self.total, now - self._start_ts)

    return _ByteTqdm


def cuda_build(driver: str) -> str:
    major = int(driver.split(".")[0])
    if major < 570:
        raise RuntimeError("Tela 需要 NVIDIA R570 或更新驱动")
    return "cu134" if major >= 580 else "cu128"


def install(root: Path, build: str, check_cancel: Callable[[], None] | None = None) -> Path:
    target = root / f"v{VERSION}-{build}"
    binary = target / "bin/tela"
    if not binary.is_file():
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < 3 * 2**30:
            raise OSError("安装 Tela 至少需要 3 GiB 本地临时空间")
        name = f"tela-linux-x86_64-{build}.tar.gz"
        url = f"https://github.com/sfumato-ai/tela/releases/download/v{VERSION}/{name}"
        print(f"下载并校验 Tela {VERSION} {build}…", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            archive = Path(tmp) / name
            digest = hashlib.sha256()
            with (
                httpx.stream("GET", url, follow_redirects=True, timeout=120) as response,
                archive.open("wb") as out,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes(1024 * 1024):
                    if check_cancel:
                        check_cancel()
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != ARCHIVES[build]:
                raise ValueError("Tela 发行包 SHA256 不匹配，拒绝解压")
            release = Path(tmp) / "release"
            with tarfile.open(archive) as tar:
                tar.extractall(release, filter="data")
            (release / "bin/tela").chmod(0o755)
            release.rename(target)
    actual = subprocess.check_output([binary, "--version"], text=True, timeout=30)
    if f"tela {VERSION} " not in actual:
        raise RuntimeError(f"Tela 二进制版本不符，检查 {binary}")
    return binary


def install_slerp(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"libtela-slerp-{SLERP_SHA256[:12]}.so"
    if target.is_file():
        with target.open("rb") as cached:
            if hashlib.file_digest(cached, "sha256").hexdigest() == SLERP_SHA256:
                return target
    url = (
        "https://github.com/L-CodeSpace/h3-combo/releases/download/"
        f"{SLERP_RELEASE}/libtela-slerp.so"
    )
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        library = Path(tmp) / "libtela-slerp.so"
        digest = hashlib.sha256()
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with library.open("wb") as out:
                for chunk in response.iter_bytes(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
        if digest.hexdigest() != SLERP_SHA256:
            raise ValueError("Tela SLERP 库 SHA256 不匹配，拒绝加载")
        library.replace(target)
    return target


def prepare_runtime(
    root: Path,
    report: dict[str, Any],
    *,
    check_cancel: Callable[[], None] | None = None,
    creation: bool = False,
    need_slerp: bool = False,
) -> Path:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Tela 仅支持 Linux x86_64 CUDA 环境")
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("缺少 nvidia-smi，请使用带 GPU 的 Colab 运行时")
    driver, capability = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=driver_version,compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=15,
        )
        .strip()
        .split(",", 1)
    )
    build = cuda_build(driver)
    # 常规创作与对比均优先使用官方最新 Tela（R580+ 自动启用 cu134 L2::cache_hint）；
    # 仅在 SM 8.9 显式请求中间 SLERP 随机度 (1..99%) 时按需加载 cu128 + libtela-slerp.so。
    use_slerp = creation and need_slerp and capability.strip() == "8.9"
    if use_slerp:
        build = "cu128"
    info: dict[str, Any] = {
        "version": VERSION,
        "driver": driver,
        "build": build,
        "archive_sha256": ARCHIVES[build],
    }
    report["tela"] = info
    start = time.monotonic()
    binary = install(root, build, check_cancel)
    if check_cancel:
        check_cancel()
    info["install_s"] = round(time.monotonic() - start, 3)

    probe = subprocess.run(
        [binary, "doctor", "--json"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "TELA_OFFLINE": "1"},
    )
    if not probe.stdout.strip():
        raise RuntimeError(f"Tela doctor 无输出，退出码 {probe.returncode} {probe.stderr[-500:]}")
    doctor = json.loads(probe.stdout)
    gpu = doctor["gpu"]
    info["gpu"] = gpu
    if not gpu["ok"] or not gpu["kernel_image_ok"] or gpu["cc"] not in (86, 89, 120, 121):
        raise RuntimeError(f"Tela 预编译内核与当前 GPU 不兼容 {gpu}")
    if use_slerp:
        report["slerp_library"] = install_slerp(binary.parents[1] / "lib")
    return binary


@dataclass(frozen=True)
class Weight:
    repo: str
    revision: str
    path: str
    size: int
    local_rel: str | None = None
    gated: bool = False

    @property
    def name(self) -> str:
        return self.local_rel or Path(self.path).name


H3 = "Comfy-Org/MiniMax-H3"
RELAY_REV = "202c35eb0a5bb64b7017d5a09ea9acea87b7a081"
RELAY_DIT = Weight(
    "Comfy-Org/RelayVSR",
    RELAY_REV,
    "diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors",
    5163295248,
)
RELAY_VAE = Weight(
    "Comfy-Org/RelayVSR", RELAY_REV, "vae/relayvsr_flash_vae_x2_fp32.safetensors", 127759464
)
RELAY_X4_DIT = Weight(
    "Comfy-Org/RelayVSR",
    RELAY_REV,
    "diffusion_models/relayvsr_x4_int8_convrot.safetensors",
    5164179952,
)
RELAY_X4_VAE = Weight(
    "Comfy-Org/RelayVSR", RELAY_REV, "vae/relayvsr_flash_vae_x4_fp32.safetensors", 127759784
)
SEEDVR2_REV = "a31b4bb015e3c4c5e0f518cfbe071c808e3929ce"
SEEDVR2_3B = Weight(
    "Comfy-Org/SeedVR2",
    SEEDVR2_REV,
    "diffusion_models/seedvr2_3b_int8_convrot.safetensors",
    3458259704,
)
SEEDVR2_7B = Weight(
    "Comfy-Org/SeedVR2",
    SEEDVR2_REV,
    "diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors",
    8334897976,
)
SEEDVR2_VAE = Weight(
    "Comfy-Org/SeedVR2",
    SEEDVR2_REV,
    "vae/seedvr2_ema_vae_fp16.safetensors",
    501324814,
)
REV = "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e"
VIDEO = Weight(H3, REV, "vae/minimax_h3_video_vae_int8_convrot.safetensors", 2811065184)
VIDEO_FP16 = Weight(H3, REV, "vae/minimax_h3_video_vae_fp16.safetensors", 5207808496)
AUDIO = Weight(H3, REV, "vae/minimax_h3_audio_vae_fp32.safetensors", 605254808)
INT8 = Weight(
    H3, REV, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", 20970379616
)
REF2VA_INT8 = Weight(
    H3, REV, "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", 20970379616
)
REF2VA_INT4 = Weight(
    "sfumato-ai/MiniMax-H3-Singularity",
    "c96841823fd9c86fcd0243dd514a399b0587bd52",
    "v1.3/minimax-h3-singularity-v1.3-ref2va-int4.safetensors",
    11773627872,
    local_rel="minimax-h3-singularity-v1.3-ref2va-int4.safetensors",
)
REF2VA_SINGULARITY_V3 = Weight(
    "DataifyResearch/Minimax-h3_Singularity_V3",
    "6a071b1cab44c5ace5b611644673683005d42653",
    "Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors",
    20967647456,
)
VIGGLE_REV = "f243076c4718e2727f52c31f5774845d789235ea"
VIGGLE_SWAP_INT4 = Weight(
    "sfumato-ai/Viggle-Remake-INT4",
    VIGGLE_REV,
    "dit/viggle-remake-swap-int4.safetensors",
    11773627872,
    local_rel="viggle-remake-swap-int4.safetensors",
)
VIGGLE_EDIT_INT4 = Weight(
    "sfumato-ai/Viggle-Remake-INT4",
    VIGGLE_REV,
    "dit/viggle-remake-edit-int4.safetensors",
    11773627872,
    local_rel="viggle-remake-edit-int4.safetensors",
)
INT4 = Weight(
    "sfumato-ai/MiniMax-H3-INT4",
    "8d84e5ea06fcb341efb78478c2f5a947452f34d9",
    "dit/minimax-h3-fl2va-int4.safetensors",
    11773627872,
)
IMAGE_INT4 = Weight(
    INT4.repo,
    INT4.revision,
    "dit/minimax-h3-image-int4.safetensors",
    11778080728,
    local_rel="minimax-h3-image-int4.safetensors",
)
TEXT_INT4 = Weight(
    INT4.repo, INT4.revision, "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors", 14725124160
)
ANYFLOW = Weight(
    "sfumato-ai/AnyFlow2-H3-safetensors",
    "307aed09492004934638de633180ac1b718b82fb",
    "anyflow2_h3_t2va_33b_4step_bf16.safetensors",
    2781163424,
)
ANYFLOW_REF2VA = Weight(
    "sfumato-ai/AnyFlow2-H3-safetensors",
    "307aed09492004934638de633180ac1b718b82fb",
    "anyflow2_h3_ref2va_33b_4step_bf16.safetensors",
    2781163424,
)
PIKA_FLEX = Weight(
    H3,
    REV,
    "loras/pika_h3_flex_ref2va_v1_bf16.safetensors",
    1956172304,
)

PI_H3_REPO = "Lakonik/pi-H3"
PI_H3_REV = "dc5e89e06d898f014f705e6b1108fa5b25f3b396"
# pi-H3 1.5 免解码器 DWD 适配器（2 / 4 步，2.04 GiB）
DWD = {
    steps: Weight(
        PI_H3_REPO,
        PI_H3_REV,
        f"pi_h3_1_5_{steps}step_dwd_adapter_int8_convrot.safetensors",
        2192176240,
    )
    for steps in (2, 4)
}
# pi-H3 1.5 标准 Video VAE 适配器（2 / 4 步，480 MiB，规避 DWD 额外人声）
PI_VAE = {
    steps: Weight(
        PI_H3_REPO,
        PI_H3_REV,
        f"pi_h3_1_5_{steps}step_adapter/diffusion_pytorch_model.safetensors",
        503383808,
        local_rel=f"pi_h3_1_5_{steps}step_adapter/diffusion_pytorch_model.safetensors",
    )
    for steps in (2, 4)
}

IMAGE = Weight(
    "Comfy-Org/MiniMax-H3-Image",
    "bacff39403ac8e4a4cb6e34d5a130455b3da3bf2",
    "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
    20979314802,
)
IMAGE_VAE = Weight(
    IMAGE.repo, IMAGE.revision, "vae/minimax_h3_image_vae_fp16.safetensors", 1168505312
)
OSTRIS_IMAGE_VAE = Weight(
    "ostris/ostris_h3_image_vae",
    "98d01c458011fb20f48c27a81ec260729daf4a3f",
    "ostris_h3_image_vae_fp16.safetensors",
    1168505512,
)

# Ideogram 4.6 dev (9.3B INT8-ConvRot + Qwen3-VL-8B INT8 + Flux.2 32-ch VAE，门控仓库需 HF_TOKEN)
IDEOGRAM_REPO = "ideogram-ai/Ideogram-4.6-dev-Comfy"
IDEOGRAM_REV = "d93b2476272e07ca999f8931ed950b7d8691c2ac"
IDEOGRAM_DIT = Weight(
    IDEOGRAM_REPO,
    IDEOGRAM_REV,
    "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
    9588217306,
    gated=True,
)
IDEOGRAM_TEXT = Weight(
    IDEOGRAM_REPO,
    IDEOGRAM_REV,
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    9350798360,
    gated=True,
)
IDEOGRAM_VAE = Weight(
    IDEOGRAM_REPO,
    IDEOGRAM_REV,
    "vae/flux2-vae.safetensors",
    336211292,
    gated=True,
)

# H3 实时去噪草图预览专用轻量 TAEH3 解码器（9.44 MiB，TELA_OFFLINE=1 时挂载至 vae_approx/）
TAEH3 = Weight(
    "sfumato-ai/TAEH3",
    "1325c1f372f703224086073c3b1596985d0d172b",
    "taeh3_decoder_int8.safetensors",
    9902232,
)

# 零 PyTorch ONNX Runtime 透明通道抠图权重（MIT 开源非门控，CPU 独立推理零显存占抢）
BEN2_ONNX = Weight(
    "PramaLLC/BEN2",
    "e48a20765fb421d19dcdb0bf3cc61e802ca5ec8f",
    "BEN2_Base.onnx",
    222932053,
)
BIREFNET_MATTING_ONNX = Weight(
    "emrikol/birefnet-matting-onnx",
    "0d58d809b3a360b44c556223d2f5812aeace9ba3",
    "birefnet-matting.onnx",
    940840787,
)
# 零 PyTorch ONNX Runtime 视频 2× 插帧权重（RIFE 4.25 Lite，MIT 开源，24fps → 48fps）
RIFE_V425_ONNX = Weight(
    "t9749/rife-4.25-lite-onnx",
    "8d1488a82e19fd2f2ca5b3ee1d1bfacd6787b9df",
    "rife_v425lite.onnx",
    22677513,
)


def resolve_onnx_weight(
    weight: Weight,
    *,
    hf_token: str | None = None,
    progress: Callable[[str, float | None], None] | None = None,
) -> Path:
    """按需从 HuggingFace 缓存获取或下载单个 ONNX 抠图模型，并校验精确字节大小。"""
    hub = importlib.import_module("huggingface_hub")
    cache = Path(importlib.import_module("huggingface_hub.constants").HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    token = _resolve_hf_token(hf_token)
    cached = hub.try_to_load_from_cache(weight.repo, weight.path, revision=weight.revision)
    hit = isinstance(cached, str)
    if not hit:
        free = shutil.disk_usage(cache).free
        if weight.size + 1 * 2**30 > free:
            raise OSError(
                f"下载抠图模型 {weight.name} 需要 {weight.size / 2**20:.0f} MiB，"
                f"缓存盘剩余 {free / 2**30:.1f} GiB，空间不足。"
            )
    if progress is not None:
        action = "命中缓存" if hit else "下载抠图模型"
        progress(f"{action} {weight.name}（{weight.size / 2**20:.0f} MiB）", None)

    def _on_bytes(_name: str, current: float, total: float, _elapsed: float) -> None:
        if progress is not None and total > 0:
            progress(
                f"下载 {weight.name} · {current / 2**20:.0f}/{total / 2**20:.0f} MiB",
                min(1.0, max(0.0, current / total)),
            )

    path = Path(
        hub.hf_hub_download(
            weight.repo,
            weight.path,
            revision=weight.revision,
            token=token,
            tqdm_class=make_byte_progress_class(_on_bytes, 1.5),
        )
    )
    if path.stat().st_size != weight.size:
        raise ValueError(f"ONNX 权重大小异常 {weight.name}（实测 {path.stat().st_size}）")
    return path


def _resolve_hf_token(explicit: str | None = None) -> str | None:
    for cand in (
        explicit,
        os.getenv("H3_HF_TOKEN"),
        os.getenv("HF_TOKEN"),
        os.getenv("HUGGING_FACE_HUB_TOKEN"),
    ):
        if cand and cand.strip():
            return cand.strip()
    return None


def prepare_weights(
    models: Path,
    weights: list[tuple[str, Weight]],
    records: list[dict[str, Any]],
    progress: Callable[[str, float | None], None],
    *,
    hf_token: str | None = None,
) -> None:
    hub = importlib.import_module("huggingface_hub")
    cache = Path(importlib.import_module("huggingface_hub.constants").HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    token = _resolve_hf_token(hf_token)
    pending = []
    for folder, weight in weights:
        dest = models / folder / weight.name
        cached = hub.try_to_load_from_cache(weight.repo, weight.path, revision=weight.revision)
        hit = isinstance(cached, str)
        if not hit and weight.gated and not token:
            raise PermissionError(
                f"模型权重 {weight.repo} 为 HuggingFace 门控仓库，"
                f"请先在 https://huggingface.co/{weight.repo} 同意许可协议并在环境配置 HF_TOKEN。"
            )
        pending.append((weight, dest, hit))
    required = sum(w.size for w, _, hit in pending if not hit)
    free = shutil.disk_usage(cache).free
    if required + 3 * 2**30 > free:
        raise OSError(
            f"本组还需下载 {required / 2**30:.1f} GiB，缓存盘剩余 {free / 2**30:.1f} GiB，"
            "请预留至少 3 GiB 余量"
        )
    for idx, (weight, dest, hit) in enumerate(pending, 1):
        role = {
            "diffusion_models": "主干",
            "text_encoders": "文本编码器",
            "loras": "适配器",
            "vae": "解码器",
            "vae_approx": "预览解码器",
        }.get(dest.parts[len(models.parts)], "权重")
        label = f"权重 {idx}/{len(pending)} · {role}"
        progress(
            f"{label} · {'检查缓存' if hit else '准备下载'} {weight.size / 2**30:.2f} GiB", None
        )

        def downloaded(
            _name: str, current: float, total: float, _elapsed: float, title: str = label
        ) -> None:
            progress(
                f"{title} · 下载 {current / 2**30:.2f}/{total / 2**30:.2f} GiB",
                min(1.0, max(0.0, current / total)),
            )

        print(
            f"{'缓存' if hit else '下载'} {weight.name} ({weight.size / 2**30:.2f} GiB)", flush=True
        )
        start = time.monotonic()
        try:
            path = Path(
                hub.hf_hub_download(
                    weight.repo,
                    weight.path,
                    revision=weight.revision,
                    token=token,
                    tqdm_class=make_byte_progress_class(downloaded, 3.0),
                )
            )
        except Exception as exc:
            msg = str(exc).lower()
            if weight.gated and ("401" in msg or "403" in msg or "gated" in msg or "access" in msg):
                raise PermissionError(
                    f"下载门控仓库 {weight.repo} 被拒绝：请确认所用 HF_TOKEN 已在 "
                    f"https://huggingface.co/{weight.repo} 同意协议并具备读取权限。"
                ) from exc
            raise
        if path.stat().st_size != weight.size:
            raise ValueError(f"权重大小异常 {weight.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        dest.symlink_to(path.absolute())
        records.append(
            {
                "repo": weight.repo,
                "revision": weight.revision,
                "path": weight.path,
                "bytes": weight.size,
                "cache_hit": hit,
                "fetch_s": round(time.monotonic() - start, 3),
            }
        )
        progress(f"{label} · 已校验大小", None)


@dataclass(frozen=True)
class WeightBundle:
    """可供用户提前预下载到 HF 本地缓存的权重组合（支持 Tela/ONNX 与 Diffusers 整仓）。"""

    bundle_id: str
    name: str
    description: str
    category: str
    weights: tuple[tuple[str, Weight], ...] = ()
    hf_repo: str | None = None
    approx_bytes: int = 0
    repo_gated: bool = False

    @property
    def gated(self) -> bool:
        return self.repo_gated or any(w.gated for _, w in self.weights)


WAN22_LIGHTNING_T2V_HIGH = Weight(
    "lightx2v/Wan2.2-Lightning",
    "main",
    "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0/high_noise_model.safetensors",
    1_226_977_424,
)
WAN22_LIGHTNING_T2V_LOW = Weight(
    "lightx2v/Wan2.2-Lightning",
    "main",
    "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0/low_noise_model.safetensors",
    1_226_977_424,
)
WAN22_LIGHTNING_I2V_HIGH = Weight(
    "lightx2v/Wan2.2-Lightning",
    "main",
    "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors",
    1_226_977_424,
)
WAN22_LIGHTNING_I2V_LOW = Weight(
    "lightx2v/Wan2.2-Lightning",
    "main",
    "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors",
    1_226_977_424,
)


def _diffusers_snapshot_bundles() -> tuple[WeightBundle, ...]:
    from h3_combo.model_registry import DIFFUSERS_REGISTRY_ENTRIES

    return tuple(
        WeightBundle(
            bundle_id=entry.bundle_id,
            name=f"{entry.name}（免 Token）",
            description=entry.description,
            category=entry.category,
            weights=(),
            hf_repo=entry.hf_repo_id,
            approx_bytes=round(entry.approx_disk_gib * (2**30)),
            repo_gated=entry.gated,
        )
        for entry in DIFFUSERS_REGISTRY_ENTRIES
        if entry.hf_repo_id
    )


WEIGHT_BUNDLES: tuple[WeightBundle, ...] = (
    WeightBundle(
        bundle_id="pih3_vae",
        name="π-H3 1.5 高质量视频（Video VAE FP16）",
        description=(
            "默认视频主力档：H3 INT8 主干 + 32B W4A8 文本编码器 + "
            "π-H3 4 步适配器 + FP16 视频与立体声 VAE"
        ),
        category="video",
        weights=(
            ("diffusion_models", INT8),
            ("text_encoders", TEXT_INT4),
            ("loras", PI_VAE[4]),
            ("vae", AUDIO),
            ("vae", VIDEO),
            ("vae", VIDEO_FP16),
        ),
    ),
    WeightBundle(
        bundle_id="pih3_int4",
        name="AnyFlow 2.0 INT4 轻量极速切换（10.97 GiB）",
        description=(
            "10.97 GiB W4A8 视频主干 + AnyFlow 2.0 纯低秩 :branch 适配器（冷载快约 2 倍、"
            "热停泊仅占约 11.5 GiB 内存，支持与生图模型同时热停泊 6 秒秒切，按需下载）"
        ),
        category="video",
        weights=(
            ("diffusion_models", INT4),
            ("text_encoders", TEXT_INT4),
            ("loras", ANYFLOW),
            ("vae", AUDIO),
            ("vae", VIDEO),
            ("vae", VIDEO_FP16),
        ),
    ),
    WeightBundle(
        bundle_id="ref2va",
        name="MiniMax-H3 Ref2VA 多图与视频参考生视频",
        description=(
            "Ref2VA INT8 主干 + AnyFlow 2.0 4 步 / Pika Flex 6 步 LoRA + "
            "视频编解码 VAE（与主力档共享 32B W4A8 编码器与音频 VAE）"
        ),
        category="video",
        weights=(
            ("diffusion_models", REF2VA_INT8),
            ("text_encoders", TEXT_INT4),
            ("loras", ANYFLOW_REF2VA),
            ("loras", PIKA_FLEX),
            ("vae", AUDIO),
            ("vae", VIDEO),
            ("vae", VIDEO_FP16),
        ),
    ),
    WeightBundle(
        bundle_id="ref2va_int4",
        name="MiniMax-H3 Ref2VA W4A8 轻量极速（Singularity INT4）",
        description=(
            "10.96 GiB INT4 量化 Ref2VA 主干（体积比 INT8 直降 44%、冷载入快约 2 倍、"
            "峰值显存约 17 GiB），共享 AnyFlow / Pika Flex 与编解码 VAE（按需下载）"
        ),
        category="video",
        weights=(
            ("diffusion_models", REF2VA_INT4),
            ("text_encoders", TEXT_INT4),
            ("loras", ANYFLOW_REF2VA),
            ("loras", PIKA_FLEX),
            ("vae", AUDIO),
            ("vae", VIDEO),
            ("vae", VIDEO_FP16),
        ),
    ),
    WeightBundle(
        bundle_id="ref2va_singularity_v3",
        name="MiniMax-H3 Singularity V3（电影动感 Ref2VA INT8）",
        description=(
            "Singularity V3 Ref2VA+FL2VA 分层融合 INT8 主干（19.53 GiB），重点强化高动态打斗、"
            "电影感 HDR 光影与音频参考协同（共享 AnyFlow / Pika / 32B 编码器与 VAE）"
        ),
        category="video",
        weights=(
            ("diffusion_models", REF2VA_SINGULARITY_V3),
            ("text_encoders", TEXT_INT4),
            ("loras", ANYFLOW_REF2VA),
            ("loras", PIKA_FLEX),
            ("vae", AUDIO),
            ("vae", VIDEO),
            ("vae", VIDEO_FP16),
        ),
    ),
    WeightBundle(
        bundle_id="viggle_remake_int4",
        name="Viggle Remake INT4（角色换人 + 视频编辑 · 6 步）",
        description=(
            "Sfumato 全 Hessian 校准 Swap + Edit 双 10.96 GiB W4A8 主干，"
            "1 段源动作视频 + 角色参考图 6 步完成换人重拍或视频编辑并无损保留原声"
        ),
        category="video",
        weights=(
            ("diffusion_models", VIGGLE_SWAP_INT4),
            ("diffusion_models", VIGGLE_EDIT_INT4),
            ("text_encoders", TEXT_INT4),
            ("vae", AUDIO),
            ("vae", VIDEO),
            ("vae", VIDEO_FP16),
        ),
    ),
    WeightBundle(
        bundle_id="pih3_dwd",
        name="π-H3 1.5 极速/均衡视频（DWD 免解码）",
        description=(
            "省去视频 VAE 解码，覆盖 2 步极速与 4 步均衡档"
            "（与高质量档共享主干、文本编码器与音频 VAE）"
        ),
        category="video",
        weights=(
            ("diffusion_models", INT8),
            ("text_encoders", TEXT_INT4),
            ("loras", DWD[2]),
            ("loras", DWD[4]),
            ("vae", AUDIO),
        ),
    ),
    WeightBundle(
        bundle_id="h3_image",
        name="MiniMax H3-Image 4K 生图",
        description=(
            "H3-Image INT8 主干 + 共享 32B W4A8 文本编码器 + H3 原版 FP16 解码器（最高 16.82 MP）"
        ),
        category="image",
        weights=(
            ("diffusion_models", IMAGE),
            ("text_encoders", TEXT_INT4),
            ("vae", IMAGE_VAE),
        ),
    ),
    WeightBundle(
        bundle_id="h3_image_int4",
        name="MiniMax H3-Image INT4 轻量秒切（10.97 GiB）",
        description=(
            "Sfumato 全 Hessian 校准 W4A8 生图主干（10.97 GiB，峰值显存 13.1 GiB），"
            "支持在 53 GB 内存下与 π-H3 INT4 / Viggle INT4 三模型同驻热停泊 3 秒秒切"
        ),
        category="image",
        weights=(
            ("diffusion_models", IMAGE_INT4),
            ("text_encoders", TEXT_INT4),
            ("vae", IMAGE_VAE),
        ),
    ),
    WeightBundle(
        bundle_id="ostris_image_vae",
        name="Ostris 2D VAE（H3-Image 高清细节解码器 · 1.11 GiB）",
        description=(
            "Tela 0.6.3 推荐的 H3-Image 替代 2D VAE（免 HF_TOKEN），细节锐度优于原版解码器"
        ),
        category="image",
        weights=(("vae", OSTRIS_IMAGE_VAE),),
    ),
    *_diffusers_snapshot_bundles(),
    WeightBundle(
        bundle_id="wan22_lightning_lora",
        name="Wan 2.2 LightX2V 4/8 步加速 LoRA（T2V + I2V 双阶段 · 4.57 GiB）",
        description=(
            "lightx2v/Wan2.2-Lightning 高低噪双阶段蒸馏 LoRA（免 HF_TOKEN），"
            "开启后 Wan 2.2 A14B 仅需 4～8 步免 CFG 极速出片"
        ),
        category="video",
        weights=(
            ("loras", WAN22_LIGHTNING_T2V_HIGH),
            ("loras", WAN22_LIGHTNING_T2V_LOW),
            ("loras", WAN22_LIGHTNING_I2V_HIGH),
            ("loras", WAN22_LIGHTNING_I2V_LOW),
        ),
    ),
    WeightBundle(
        bundle_id="ideogram_46",
        name="Ideogram 4.6 dev 排版与多图编辑",
        description=(
            "9.3B INT8 主干 + Qwen3-VL 8B INT8 + Flux.2 VAE（门控仓库，首次需配置 HF_TOKEN）"
        ),
        category="image",
        weights=(
            ("diffusion_models", IDEOGRAM_DIT),
            ("text_encoders", IDEOGRAM_TEXT),
            ("vae", IDEOGRAM_VAE),
        ),
    ),
    WeightBundle(
        bundle_id="matting_ben2",
        name="BEN2 极速透明抠图（ONNX · 213 MB）",
        description=(
            "默认透明通道 PNG 抠图引擎，纯 ONNX Runtime CPU 独立推理，零显存占用（按需下载）"
        ),
        category="image",
        weights=(("onnx", BEN2_ONNX),),
    ),
    WeightBundle(
        bundle_id="matting_birefnet",
        name="BiRefNet Matting 发丝精细抠图（ONNX · 897 MB）",
        description=(
            "高精度连续 Alpha 抠图引擎，擅长复杂发丝与玻璃/轻纱等半透明边缘，"
            "支持空闲 GPU 极速抠图或 CPU 独立运行（按需下载）"
        ),
        category="image",
        weights=(("onnx", BIREFNET_MATTING_ONNX),),
    ),
    WeightBundle(
        bundle_id="rife_v425",
        name="RIFE 4.25 Lite 视频 2× 插帧（ONNX · 22 MB）",
        description=(
            "MIT 开源零 PyTorch ONNX GPU 2× 补帧模型，将 24fps 视频一键升级至 48fps 丝滑播放，"
            "无损保留 32kHz 立体声音轨（按需下载）"
        ),
        category="video",
        weights=(("onnx", RIFE_V425_ONNX),),
    ),
    WeightBundle(
        bundle_id="upscaler_seedvr2_3b",
        name="SeedVR2 3B INT8 ×2 图/视频超分（3.69 GiB）",
        description=(
            "Tela 原生 1 步 3D NaDiT + EMA VAE 独立超分，支持 PNG 与 MP4 2× 细节重建（默认轻快档）"
        ),
        category="video",
        weights=(
            ("diffusion_models", SEEDVR2_3B),
            ("vae", SEEDVR2_VAE),
        ),
    ),
    WeightBundle(
        bundle_id="upscaler_seedvr2_7b",
        name="SeedVR2 7B Sharp INT8 ×2 旗舰超分（8.23 GiB）",
        description=(
            "Tela 原生 SeedVR2 7B Sharp INT8 旗舰细节重建超分，共享 EMA VAE，极强锐度与纹理恢复"
        ),
        category="video",
        weights=(
            ("diffusion_models", SEEDVR2_7B),
            ("vae", SEEDVR2_VAE),
        ),
    ),
    WeightBundle(
        bundle_id="upscaler_relayvsr_x4",
        name="RelayVSR ×4 极速 4 倍图/视频超分（4.93 GiB）",
        description=(
            "Tela 原生 1 步 RelayVSR ×4 INT8 DiT + Flash VAE，数秒完成图片或视频 4× 高清放大"
        ),
        category="video",
        weights=(
            ("diffusion_models", RELAY_X4_DIT),
            ("vae", RELAY_X4_VAE),
        ),
    ),
)

WEIGHT_BUNDLE_MAP: dict[str, WeightBundle] = {b.bundle_id: b for b in WEIGHT_BUNDLES}


def _inspect_hf_repo_cache(
    _hub: Any, repo_id: str, approx_bytes: int
) -> tuple[int, int, int, bool]:
    """零网络探测 HF Diffusers 整仓本地缓存状态，返回 (bytes, cached, total, ready)。"""
    try:
        from huggingface_hub import constants as hf_constants
    except ImportError:
        return 0, 0, 3, False

    repo_dir = Path(hf_constants.HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}"
    snaps_root = repo_dir / "snapshots"
    # 直接扫描本地 snapshots 目录：Diffusers from_pretrained() 会跳过 README 等非权重文件，
    # 只要 model_index.json 存在且已缓存权重体积达到预期 85%，即判定完整就绪。
    if snaps_root.is_dir():
        try:
            snap_dirs = sorted(
                (p for p in snaps_root.iterdir() if p.is_dir()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for snap_dir in snap_dirs:
                seen_inodes: set[tuple[int, int]] = set()
                total_sz = 0
                weight_files = 0
                has_index = (snap_dir / "model_index.json").is_file() or (
                    snap_dir / "modular_model_index.json"
                ).is_file()
                for p in snap_dir.rglob("*"):
                    if not p.is_file():
                        continue
                    try:
                        st = p.resolve().stat()
                    except OSError:
                        continue
                    key = (st.st_dev, st.st_ino)
                    if key in seen_inodes:
                        continue
                    seen_inodes.add(key)
                    total_sz += st.st_size
                    if p.suffix == ".safetensors":
                        weight_files += 1
                if has_index and weight_files > 0 and total_sz >= int(approx_bytes * 0.85):
                    return max(total_sz, approx_bytes), weight_files, weight_files, True
        except OSError:
            pass
    # 未完整缓存时统计 blobs 目录下已完成的权重体积
    blobs_dir = repo_dir / "blobs"
    if blobs_dir.is_dir():
        try:
            part_bytes = 0
            part_files = 0
            for p in blobs_dir.iterdir():
                if (
                    p.is_file()
                    and not p.name.endswith(".incomplete")
                    and not p.name.endswith(".lock")
                ):
                    sz = p.stat().st_size
                    part_bytes += sz
                    if sz >= 10 * 1024 * 1024:
                        part_files += 1
            capped = min(part_bytes, max(0, approx_bytes - 1)) if approx_bytes > 0 else part_bytes
            return capped, part_files, max(part_files, 3), False
        except OSError:
            pass
    return 0, 0, 3, False


def inspect_weight_bundles(hf_token: str | None = None) -> tuple[bool, list[dict[str, Any]]]:
    """查询各 Tela / Diffusers 权重包的本地 HF 缓存命中状态（不触发网络请求，无 GPU 消耗）。"""
    token_ok = bool(_resolve_hf_token(hf_token))
    hub: Any | None
    try:
        hub = importlib.import_module("huggingface_hub")
    except ModuleNotFoundError:
        hub = None

    items: list[dict[str, Any]] = []
    for bundle in WEIGHT_BUNDLES:
        if bundle.hf_repo:
            total_bytes = bundle.approx_bytes
            if hub is not None:
                cached_bytes, cached_files, total_files, ready = _inspect_hf_repo_cache(
                    hub, bundle.hf_repo, total_bytes
                )
            else:
                cached_bytes, cached_files, total_files, ready = 0, 0, 3, False
            missing_bytes = 0 if ready else max(0, total_bytes - cached_bytes)
            items.append(
                {
                    "bundle_id": bundle.bundle_id,
                    "name": bundle.name,
                    "description": bundle.description,
                    "category": bundle.category,
                    "gated": bundle.gated,
                    "total_files": total_files,
                    "cached_files": cached_files,
                    "total_gib": round(total_bytes / 2**30, 2),
                    "cached_gib": round(min(cached_bytes, total_bytes) / 2**30, 2),
                    "missing_gib": round(missing_bytes / 2**30, 2),
                    "ready": ready,
                }
            )
            continue

        total_bytes = 0
        cached_bytes = 0
        cached_files = 0
        for _, weight in bundle.weights:
            total_bytes += weight.size
            hit = False
            if hub is not None:
                try:
                    found = hub.try_to_load_from_cache(
                        weight.repo, weight.path, revision=weight.revision
                    )
                    hit = isinstance(found, str)
                except Exception:
                    hit = False
            if hit:
                cached_bytes += weight.size
                cached_files += 1
        missing_bytes = max(0, total_bytes - cached_bytes)
        items.append(
            {
                "bundle_id": bundle.bundle_id,
                "name": bundle.name,
                "description": bundle.description,
                "category": bundle.category,
                "gated": bundle.gated,
                "total_files": len(bundle.weights),
                "cached_files": cached_files,
                "total_gib": round(total_bytes / 2**30, 2),
                "cached_gib": round(cached_bytes / 2**30, 2),
                "missing_gib": round(missing_bytes / 2**30, 2),
                "ready": missing_bytes == 0,
            }
        )
    return token_ok, items


class TelaWeightPrefetcher:
    """单并发后台权重预下载器，将选定 Tela 权重包提前拉入 HF 缓存，不占用显存。"""

    def __init__(self, *, hf_token: str | None = None) -> None:
        self._hf_token = hf_token
        self._lock = threading.Lock()
        self._active_bundle_id: str | None = None
        self._message: str = ""
        self._progress: float | None = None
        self._last_error: str | None = None

    def snapshot(self) -> dict[str, Any]:
        token_ok, bundles = inspect_weight_bundles(self._hf_token)
        with self._lock:
            return {
                "hf_token_configured": token_ok,
                "downloading": self._active_bundle_id is not None,
                "active_bundle_id": self._active_bundle_id,
                "message": self._message,
                "progress": self._progress,
                "last_error": self._last_error,
                "bundles": bundles,
            }

    def start(self, bundle_id: str) -> dict[str, Any]:
        bundle = WEIGHT_BUNDLE_MAP.get(bundle_id)
        if bundle is None:
            raise KeyError(f"未知权重包: {bundle_id}")
        with self._lock:
            if self._active_bundle_id is not None:
                raise RuntimeError(f"正在预下载 {self._active_bundle_id}，请等待完成后再发起。")
            self._active_bundle_id = bundle_id
            self._message = f"准备预下载 {bundle.name}..."
            self._progress = 0.0
            self._last_error = None

        thread = threading.Thread(
            target=self._run,
            args=(bundle,),
            name=f"tela-prefetch-{bundle_id}",
            daemon=True,
        )
        thread.start()
        return self.snapshot()

    def _run(self, bundle: WeightBundle) -> None:
        def on_progress(msg: str, frac: float | None) -> None:
            with self._lock:
                self._message = msg
                if frac is not None:
                    self._progress = round(frac, 4)

        try:
            if bundle.hf_repo:
                hub = importlib.import_module("huggingface_hub")
                on_progress(f"正在拉取 Diffusers 整仓 {bundle.hf_repo}…", 0.1)
                token = _resolve_hf_token(self._hf_token)
                hub.snapshot_download(repo_id=bundle.hf_repo, token=token)
            else:
                with tempfile.TemporaryDirectory(prefix="h3-prefetch-") as tmp:
                    prepare_weights(
                        Path(tmp),
                        list(bundle.weights),
                        [],
                        on_progress,
                        hf_token=self._hf_token,
                    )
            with self._lock:
                self._message = f"{bundle.name} 已全部缓存就绪"
                self._progress = 1.0
        except Exception as exc:
            with self._lock:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._message = f"预下载失败：{exc}"
        finally:
            with self._lock:
                self._active_bundle_id = None
