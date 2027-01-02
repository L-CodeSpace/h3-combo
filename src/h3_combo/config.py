from __future__ import annotations

import json
import os
import shutil
import subprocess
from enum import StrEnum
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EngineMode(StrEnum):
    """推理引擎执行后端模式。"""

    AUTO = "auto"
    CUDA = "cuda"
    MOCK = "mock"


class HardwareTier(StrEnum):
    """探测到的硬件档位。"""

    L4_24G = "L4_24G"
    A100_40G = "A100_40G"
    A100_80G = "A100_80G"
    H100_80G = "H100_80G"
    CUSTOM_CUDA = "CUSTOM_CUDA"
    MOCK_DEV = "MOCK_DEV"


class AppSettings(BaseSettings):
    """应用运行配置，支持通过 H3_* 环境变量覆盖。"""

    model_config = SettingsConfigDict(
        env_prefix="H3_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    engine_mode: EngineMode = Field(
        default=EngineMode.AUTO,
        description="推理执行模式：auto（有 CUDA 自动启用 Tela，否则回退 mock）、cuda 或 mock。",
    )
    cache_dir: Path = Field(
        default=Path("./cache"),
        description="本地缓存与日志根目录。",
    )
    output_dir: Path = Field(
        default=Path("./outputs"),
        description="按任务 ID 隔离的输出产物根目录（outputs/<job_id>/）。",
    )
    upload_dir: Path = Field(
        default=Path("./uploads"),
        description="上传参考素材的隔离存储根目录（用于 Ideogram 4.6 多图参考编辑）。",
    )
    mock_step_delay_s: float = Field(
        default=0.05,
        ge=0.0,
        le=10.0,
        description="Mock 仿真模式下每步去噪的模拟耗时（秒）。",
    )
    mock_vram_gb: float = Field(
        default=24.0,
        ge=8.0,
        le=256.0,
        description="Mock 仿真模式模拟的 GPU 显存容量（GB）。",
    )
    mock_ram_gb: float = Field(
        default=53.0,
        ge=16.0,
        le=512.0,
        description="Mock 仿真模式模拟的系统内存容量（GB）。",
    )
    host: str = Field(default="0.0.0.0", description="FastAPI 服务监听地址。")
    port: int = Field(default=8000, ge=1, le=65535, description="FastAPI 服务监听端口。")
    hf_token: str | None = Field(
        default=None,
        description="Hugging Face 令牌（下载门控模型 Ideogram 4.6 必需，也可通过 HF_TOKEN 传入）。",
    )
    admin_secret: str = Field(
        default="",
        description=(
            "全员产物视角和 Colab 服务管理共用的可选密钥（环境变量 H3_ADMIN_SECRET）。"
            "留空时同时禁用全员产物视角和服务管理接口。"
        ),
    )
    tela_idle_s: int = Field(
        default=600,
        ge=0,
        description="空闲多久后释放驻留 Tela 引擎，0 表示任务结束立即释放。",
    )
    diffusers_python: str = Field(
        default="",
        description=(
            "可选：指定已安装 CUDA PyTorch 的外部 Python 解释器路径"
            "（留空默认自动探测 Colab /usr/bin/python3，不污染主 .venv）。"
        ),
    )
    diffusers_idle_s: int = Field(
        default=600,
        ge=0,
        description=(
            "Diffusers 独立子进程显存空闲多久后先热停泊至主机内存（默认 600 秒，与 Tela 对齐；"
            "停泊后继续空闲 30 分钟再自动退出）。"
        ),
    )
    diffusers_auto_install: bool = Field(
        default=True,
        description="首次使用 Diffusers 模型时自动向独立 cache_dir/diffusers_site 引导轻量依赖。",
    )
    qwen_image_21_repo: str = Field(
        default="",
        description=(
            "可选覆盖 Qwen-Image-2.1 Turbo 的 HuggingFace 仓库 ID"
            "（默认 SamuelTallet/Qwen-Image-2.1-Turbo-SDNQ-4bit-dynamic-hadamard256，10.74 GiB）。"
        ),
    )
    flux3_klein_repo: str = Field(
        default="",
        description=(
            "可选覆盖 FLUX 3 Image Klein 的 HuggingFace 仓库 ID"
            "（默认 OzzyGT/Flux_3_Image_Klein_sdnq_dynamic_4bit，6.19 GiB）。"
        ),
    )
    krea2_repo: str = Field(
        default="",
        description=(
            "可选覆盖 Krea-2-Turbo 的 HuggingFace 仓库 ID"
            "（默认 OzzyGT/Krea_2_Turbo_sdnq_dynamic_4bit，10.18 GiB）。"
        ),
    )
    wan22_t2v_repo: str = Field(
        default="",
        description=(
            "可选覆盖 Wan 2.2 T2V A14B 的 HuggingFace 仓库 ID"
            "（默认 Disty0/Wan2.2-T2V-A14B-SDNQ-uint4-svd-r32，23.55 GiB）。"
        ),
    )
    wan22_i2v_repo: str = Field(
        default="",
        description=(
            "可选覆盖 Wan 2.2 I2V A14B 的 HuggingFace 仓库 ID"
            "（默认 Disty0/Wan2.2-I2V-A14B-SDNQ-uint4-svd-r32，23.55 GiB）。"
        ),
    )
    wan22_lightning_repo: str = Field(
        default="",
        description=(
            "可选覆盖 Wan 2.2 LightX2V 4 步加速 LoRA 仓库 ID（默认 lightx2v/Wan2.2-Lightning）。"
        ),
    )
    output_ttl_hours: float = Field(
        default=0.0,
        ge=0.0,
        description="产物自动清理过期小时数（0 表示禁用按时间清理）。",
    )
    output_max_gb: float = Field(
        default=0.0,
        ge=0.0,
        description="产物目录最大磁盘配额（GB，0 表示不限制，超限时按最老任务逐出）。",
    )
    prompt_llm_config_path: Path | None = Field(
        default=None,
        description="外接提示词润色模型的后端持久化配置文件路径（留空默认保存在 cache_dir 内）。",
    )
    log_file: Path | None = Field(
        default=None,
        description="后端运行日志落盘文件路径（留空默认保存在 cache_dir/logs/h3_combo.log）。",
    )
    prompt_llm_base_url: str = Field(
        default="",
        description="可选的初始外接提示词润色模型 OpenAI 兼容 Base URL。",
    )
    prompt_llm_api_key: str = Field(
        default="",
        description="可选的初始外接提示词润色模型 API Key。",
    )
    prompt_llm_model: str = Field(
        default="",
        description="可选的初始外接提示词润色模型名称（如 gpt-4o-mini / gemini-2.5-flash）。",
    )
    cors_allow_origins: list[str] = Field(
        default_factory=lambda: ["*"],
        description=(
            "允许跨域访问的源列表（环境变量 H3_CORS_ALLOW_ORIGINS，支持逗号分隔或 JSON 数组）；"
            "默认 ['*'] 开放全站无限制跨域。"
        ),
    )

    @field_validator("cors_allow_origins", mode="before")
    @classmethod
    def _parse_cors_allow_origins(cls, value: Any) -> list[str]:
        if value is None or value == "":
            return ["*"]
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return ["*"]
            if text.startswith("["):
                parsed = json.loads(text)
                if not isinstance(parsed, list):
                    msg = "H3_CORS_ALLOW_ORIGINS 的 JSON 值必须是字符串数组。"
                    raise TypeError(msg)
                items = [str(item).strip() for item in parsed if str(item).strip()]
                return items or ["*"]
            items = [part.strip() for part in text.split(",") if part.strip()]
            return items or ["*"]
        if isinstance(value, (list, tuple, set)):
            items = [str(item).strip() for item in value if str(item).strip()]
            return items or ["*"]
        msg = "cors_allow_origins 必须是字符串列表或逗号分隔字符串。"
        raise ValueError(msg)

    def resolved_hf_token(self) -> str | None:
        """按优先级解析 Hugging Face Token（H3_HF_TOKEN > HF_TOKEN > HUGGING_FACE_HUB_TOKEN）。"""
        for cand in (
            self.hf_token,
            os.getenv("HF_TOKEN"),
            os.getenv("HUGGING_FACE_HUB_TOKEN"),
        ):
            if cand and cand.strip():
                return cand.strip()
        return None


class HardwareProfile(BaseModel):
    """当前 GPU 与宿主机内存能力的不可变探测快照（零 PyTorch 依赖，纯 nvidia-smi 采集）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cuda_available: bool = Field(description="当前环境是否检测到可用 CUDA GPU。")
    effective_engine: EngineMode = Field(description="实际生效的执行引擎模式（cuda 或 mock）。")
    device_name: str = Field(description="GPU 设备名称。")
    sm_major: int = Field(description="CUDA Compute Capability 主版本号。")
    sm_minor: int = Field(description="CUDA Compute Capability 次版本号。")
    total_vram_gb: float = Field(description="物理总显存容量（GB）。")
    usable_vram_gb: float = Field(description="扣除安全余量后的可用显存上限（GB）。")
    total_ram_gb: float = Field(description="宿主机物理总内存（GB）。")
    usable_ram_gb: float = Field(description="可用系统内存估算上限（GB）。")
    supports_bf16: bool = Field(description="是否原生支持 BF16 精度。")
    supports_fp8: bool = Field(description="是否原生支持 FP8 Tensor Core（Ada/Hopper+）。")
    cpu_count: int = Field(description="逻辑 CPU 核心数。")
    hardware_tier: HardwareTier = Field(description="自动识别的硬件档位。")
    recommended_features: tuple[str, ...] = Field(description="适合当前硬件的推荐功能组合。")


class LiveMemoryTelemetry(BaseModel):
    """实时显存与系统内存遥测数据。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vram_allocated_gb: float = Field(description="当前整卡已用显存（GB，nvidia-smi 口径）。")
    vram_reserved_gb: float = Field(description="当前整卡已用显存（GB，与 allocated 保持同口径）。")
    ram_total_gb: float = Field(default=0.0, description="宿主机物理总内存（GB）。")
    ram_used_gb: float = Field(description="当前系统进程已用内存（GB，不含可回收页缓存）。")
    ram_cached_gb: float = Field(
        default=0.0,
        description="Linux Page Cache + Buffers 页缓存占用（GB，含热缓存模型权重）。",
    )
    ram_free_gb: float = Field(default=0.0, description="真正未分配的物理空闲内存（GB）。")
    ram_available_gb: float = Field(description="当前系统可用内存（GB，含可安全回收页缓存）。")


def _probe_nvidia_smi() -> tuple[str, int, int, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=name,compute_cap,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return None
        name = parts[0]
        sm_parts = parts[1].split(".")
        sm_major = int(sm_parts[0])
        sm_minor = int(sm_parts[1]) if len(sm_parts) > 1 else 0
        total_vram_gb = round(float(parts[2]) / 1024.0, 2)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    else:
        return name, sm_major, sm_minor, total_vram_gb


def _classify_tier(
    device_name: str, total_vram_gb: float, sm_major: int, sm_minor: int
) -> tuple[HardwareTier, tuple[str, ...]]:
    name_upper = device_name.upper()
    default_recs = ("video_tela", "image_diffusers", "image_ideogram")
    if "H100" in name_upper or "H200" in name_upper or "B200" in name_upper or sm_major >= 9:
        return (HardwareTier.H100_80G, default_recs)
    if "A100" in name_upper and total_vram_gb >= 70.0:
        return (HardwareTier.A100_80G, default_recs)
    if "A100" in name_upper or total_vram_gb >= 36.0:
        return (HardwareTier.A100_40G, default_recs)
    if "L4" in name_upper or (20.0 <= total_vram_gb < 36.0 and sm_major >= 8 and sm_minor >= 9):
        return (HardwareTier.L4_24G, default_recs)
    return (HardwareTier.CUSTOM_CUDA, default_recs)


def probe_hardware(settings: AppSettings) -> HardwareProfile:
    """探测 CUDA 设备与主机内存能力；在无卡或 mock 模式下平稳回退。"""
    cpu_count = os.cpu_count() or 4
    vm = psutil.virtual_memory()
    host_total_ram_gb = round(vm.total / (1024**3), 2)

    gpu_info = None if settings.engine_mode == EngineMode.MOCK else _probe_nvidia_smi()
    cuda_available = gpu_info is not None

    if settings.engine_mode == EngineMode.CUDA and not cuda_available:
        msg = "已指定 H3_ENGINE_MODE=cuda，但当前运行环境未检测到可用的 NVIDIA CUDA GPU。"
        raise RuntimeError(msg)

    use_mock = settings.engine_mode == EngineMode.MOCK or not cuda_available
    if use_mock:
        total_vram_gb = round(settings.mock_vram_gb, 2)
        total_ram_gb = round(settings.mock_ram_gb, 2)
        return HardwareProfile(
            cuda_available=False,
            effective_engine=EngineMode.MOCK,
            device_name=f"模拟 CUDA GPU ({total_vram_gb:.0f}GB)",
            sm_major=8,
            sm_minor=9,
            total_vram_gb=total_vram_gb,
            usable_vram_gb=round(max(total_vram_gb - 2.0, 4.0), 2),
            total_ram_gb=total_ram_gb,
            usable_ram_gb=round(total_ram_gb * 0.85, 2),
            supports_bf16=True,
            supports_fp8=True,
            cpu_count=cpu_count,
            hardware_tier=HardwareTier.MOCK_DEV,
            recommended_features=("video_tela", "image_diffusers", "image_ideogram"),
        )

    assert gpu_info is not None
    device_name, sm_major, sm_minor, total_vram_gb = gpu_info
    usable_vram_gb = round(max(total_vram_gb - 1.5, 3.0), 2)
    usable_ram_gb = round(host_total_ram_gb * 0.85, 2)
    supports_bf16 = sm_major >= 8
    supports_fp8 = sm_major > 8 or (sm_major == 8 and sm_minor >= 9)
    tier, recommended = _classify_tier(device_name, total_vram_gb, sm_major, sm_minor)

    return HardwareProfile(
        cuda_available=True,
        effective_engine=EngineMode.CUDA,
        device_name=device_name,
        sm_major=sm_major,
        sm_minor=sm_minor,
        total_vram_gb=total_vram_gb,
        usable_vram_gb=usable_vram_gb,
        total_ram_gb=host_total_ram_gb,
        usable_ram_gb=usable_ram_gb,
        supports_bf16=supports_bf16,
        supports_fp8=supports_fp8,
        cpu_count=cpu_count,
        hardware_tier=tier,
        recommended_features=recommended,
    )


def device_used_mib() -> int:
    """采集整卡已用显存（MiB，包含 Tela 子进程与 CUDA 上下文）。"""
    result = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    return int(result.strip())


def sample_live_memory(cuda_available: bool) -> LiveMemoryTelemetry:
    """采集实时 CUDA 显存与宿主机系统内存（总容量/进程占用/页缓存/纯空闲/可用）。"""
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024**3), 2)
    ram_used_gb = round(vm.used / (1024**3), 2)
    ram_available_gb = round(vm.available / (1024**3), 2)
    raw_cached = int(getattr(vm, "cached", 0) or 0) + int(getattr(vm, "buffers", 0) or 0)
    ram_cached_gb = round(max(0, raw_cached) / (1024**3), 2)
    raw_free = int(getattr(vm, "free", vm.available) or 0)
    ram_free_gb = round(max(0, raw_free) / (1024**3), 2)

    if not cuda_available:
        return LiveMemoryTelemetry(
            vram_allocated_gb=0.0,
            vram_reserved_gb=0.0,
            ram_total_gb=ram_total_gb,
            ram_used_gb=ram_used_gb,
            ram_cached_gb=ram_cached_gb,
            ram_free_gb=ram_free_gb,
            ram_available_gb=ram_available_gb,
        )

    try:
        used_gb = round(device_used_mib() / 1024.0, 2)
    except (OSError, subprocess.SubprocessError, ValueError):
        used_gb = 0.0
    return LiveMemoryTelemetry(
        vram_allocated_gb=used_gb,
        vram_reserved_gb=used_gb,
        ram_total_gb=ram_total_gb,
        ram_used_gb=ram_used_gb,
        ram_cached_gb=ram_cached_gb,
        ram_free_gb=ram_free_gb,
        ram_available_gb=ram_available_gb,
    )
