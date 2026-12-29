from __future__ import annotations

import importlib
import json
import os
import subprocess
from enum import StrEnum
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EngineMode(StrEnum):
    """推理流水线的执行后端模式。"""

    AUTO = "auto"
    CUDA = "cuda"
    MOCK = "mock"


class HardwareTier(StrEnum):
    """探测到的硬件档位，用于自动推荐 H3 模型组合。"""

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
        description="推理执行模式：auto（有 CUDA 自动启用真卡，否则回退 mock）、cuda 或 mock。",
    )
    cache_dir: Path = Field(
        default=Path("./cache"),
        description="本地或 Google Drive 的 Hugging Face 模型权重缓存目录。",
    )
    output_dir: Path = Field(
        default=Path("./outputs"),
        description="按任务 ID 隔离的输出产物根目录（outputs/<job_id>/）。",
    )
    upload_dir: Path = Field(
        default=Path("./uploads"),
        description="上传参考素材的隔离存储根目录。",
    )
    lora_dir: Path | None = Field(
        default=None,
        description=(
            "可选的本地或 Google Drive 自定义 LoRA 目录（H3_LORA_DIR），"
            "自动扫描其中的 .safetensors 权重并展示在插件列表中。"
        ),
    )
    ram_redline_ratio: float = Field(
        default=0.85,
        ge=0.5,
        le=0.98,
        description="系统内存允许用于模型热缓存的安全红线比例上限。",
    )
    vram_headroom_gb: float = Field(
        default=2.0,
        ge=0.5,
        le=16.0,
        description="为 CUDA 上下文与显存分配碎片预留的安全余量（GB）。",
    )
    max_vram_streak: int = Field(
        default=0,
        ge=0,
        description=("显存模型连续优先执行的最大任务数；0 表示严格显存优先，避免频繁换页。"),
    )
    mock_step_delay_s: float = Field(
        default=0.05,
        ge=0.0,
        le=10.0,
        description="Mock 仿真模式下每步去噪的模拟耗时（秒）。",
    )
    mock_vram_gb: float = Field(
        default=40.0,
        ge=8.0,
        le=256.0,
        description="Mock 仿真模式模拟的 GPU 显存容量（GB）。",
    )
    mock_ram_gb: float = Field(
        default=96.0,
        ge=16.0,
        le=512.0,
        description="Mock 仿真模式模拟的系统内存容量（GB）。",
    )
    host: str = Field(default="0.0.0.0", description="FastAPI 服务监听地址。")
    port: int = Field(default=8000, ge=1, le=65535, description="FastAPI 服务监听端口。")
    hf_token: str | None = Field(default=None, description="可选的 Hugging Face 访问令牌。")
    admin_secret: str = Field(
        default="",
        description=(
            "全员产物视角和 Colab 服务管理共用的可选密钥（环境变量 H3_ADMIN_SECRET）。"
            "留空时同时禁用全员产物视角和服务管理接口。"
        ),
    )
    tela_idle_s: int = Field(
        default=600, ge=0, description="空闲多久后释放 Tela 引擎，0 为不保留。"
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
    preload_features: str = Field(
        default="",
        description=(
            "服务启动时后台自动预加载的功能清单，逗号分隔，"
            "格式如 'video_flash_fl2va:VRAM,image_t2i:RAM'。"
        ),
    )
    prompt_llm_config_path: Path | None = Field(
        default=None,
        description="外接提示词润色模型的后端持久化配置文件路径（留空默认保存在 cache_dir 内）。",
    )
    log_file: Path | None = Field(
        default=None,
        description="后端运行日志落盘文件路径（留空默认保存在 cache_dir/logs/h3_combo.log）。",
    )
    prompt_skills_dir: Path | None = Field(
        default=None,
        description=(
            "可选的外部 Prompt Skill 覆盖目录（留空默认使用 cache_dir/prompt_skills）；"
            "放入同名 .md 可热覆盖内置官方 Skill，放入 custom_global.md 可追加全局规则。"
        ),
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
    component_repo_overrides: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "可选的组件权重仓库覆写映射（环境变量 H3_COMPONENT_REPO_OVERRIDES，JSON 字典）。"
            "值支持 'org/repo'、'org/repo::subfolder' 或 'org/repo::file.safetensors'，"
            "可用于一键切换社区无审查/Abliterated 或镜像权重源。"
        ),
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

    @field_validator("component_repo_overrides", mode="before")
    @classmethod
    def _parse_component_repo_overrides(cls, value: Any) -> dict[str, str]:
        if value is None or value == "":
            return {}
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return {}
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                msg = "H3_COMPONENT_REPO_OVERRIDES 必须是 JSON 对象（字典）。"
                raise TypeError(msg)
            return {str(k).strip(): str(v).strip() for k, v in parsed.items() if str(v).strip()}
        if isinstance(value, dict):
            return {str(k).strip(): str(v).strip() for k, v in value.items() if str(v).strip()}
        msg = "component_repo_overrides 必须是字典或 JSON 对象字符串。"
        raise ValueError(msg)


class HardwareProfile(BaseModel):
    """当前 GPU 与宿主机内存能力的不可变探测快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cuda_available: bool = Field(description="当前环境是否检测到可用 CUDA GPU。")
    effective_engine: EngineMode = Field(description="实际生效的执行引擎模式（cuda 或 mock）。")
    device_name: str = Field(description="GPU 设备名称。")
    sm_major: int = Field(description="CUDA Compute Capability 主版本号。")
    sm_minor: int = Field(description="CUDA Compute Capability 次版本号。")
    total_vram_gb: float = Field(description="物理总显存容量（GB）。")
    usable_vram_gb: float = Field(description="扣除安全余量后的可用显存上限（GB）。")
    total_ram_gb: float = Field(description="宿主机物理总内存（GB）。")
    usable_ram_gb: float = Field(description="按安全红线比例折算的可用内存上限（GB）。")
    supports_bf16: bool = Field(description="是否原生支持 BF16 精度。")
    supports_fp8: bool = Field(description="是否原生支持 FP8 Tensor Core（Ada/Hopper+）。")
    cpu_count: int = Field(description="逻辑 CPU 核心数。")
    hardware_tier: HardwareTier = Field(description="自动识别的硬件档位。")
    recommended_features: tuple[str, ...] = Field(description="适合当前硬件的推荐功能组合。")


class LiveMemoryTelemetry(BaseModel):
    """实时显存与系统内存遥测数据。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vram_allocated_gb: float = Field(description="当前 PyTorch 已分配显存（GB）。")
    vram_reserved_gb: float = Field(description="当前 PyTorch 已预留显存（GB）。")
    ram_used_gb: float = Field(description="当前系统已用内存（GB）。")
    ram_available_gb: float = Field(description="当前系统可用内存（GB）。")


def _import_torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _classify_tier(
    device_name: str, total_vram_gb: float, sm_major: int, sm_minor: int
) -> tuple[HardwareTier, tuple[str, ...]]:
    name_upper = device_name.upper()
    if "H100" in name_upper or "H200" in name_upper or "B200" in name_upper or sm_major >= 9:
        return (
            HardwareTier.H100_80G,
            ("image_t2i", "image_edit", "video_flash_fl2va", "video_pro_fl2va"),
        )
    if "A100" in name_upper and total_vram_gb >= 70.0:
        return (
            HardwareTier.A100_80G,
            ("image_t2i", "image_edit", "video_flash_fl2va", "video_pro_fl2va"),
        )
    if "A100" in name_upper or total_vram_gb >= 36.0:
        return (
            HardwareTier.A100_40G,
            ("image_t2i", "image_edit", "video_flash_fl2va"),
        )
    if "L4" in name_upper or (20.0 <= total_vram_gb < 36.0 and sm_major >= 8 and sm_minor >= 9):
        return (
            HardwareTier.L4_24G,
            ("image_qwen_21_turbo", "image_flux3_klein", "image_qwen_21"),
        )
    return (HardwareTier.CUSTOM_CUDA, ("image_qwen_21_turbo", "image_flux3_klein"))


def probe_hardware(settings: AppSettings) -> HardwareProfile:
    """探测 CUDA 设备与主机内存能力；在无卡或 mock 模式下平稳回退。"""
    cpu_count = os.cpu_count() or 4
    vm = psutil.virtual_memory()
    host_total_ram_gb = round(vm.total / (1024**3), 2)

    torch_mod = _import_torch()
    cuda_available = bool(torch_mod is not None and torch_mod.cuda.is_available())

    if settings.engine_mode == EngineMode.CUDA and not cuda_available:
        msg = "已指定 H3_ENGINE_MODE=cuda，但当前运行环境未检测到可用的 CUDA GPU。"
        raise RuntimeError(msg)

    use_mock = settings.engine_mode == EngineMode.MOCK or (
        settings.engine_mode == EngineMode.AUTO and not cuda_available
    )

    if use_mock:
        total_vram_gb = round(settings.mock_vram_gb, 2)
        total_ram_gb = round(settings.mock_ram_gb, 2)
        usable_vram_gb = round(max(total_vram_gb - settings.vram_headroom_gb, 4.0), 2)
        usable_ram_gb = round(total_ram_gb * settings.ram_redline_ratio, 2)
        return HardwareProfile(
            cuda_available=False,
            effective_engine=EngineMode.MOCK,
            device_name=f"模拟 CUDA GPU ({total_vram_gb:.0f}GB)",
            sm_major=8,
            sm_minor=0,
            total_vram_gb=total_vram_gb,
            usable_vram_gb=usable_vram_gb,
            total_ram_gb=total_ram_gb,
            usable_ram_gb=usable_ram_gb,
            supports_bf16=True,
            supports_fp8=False,
            cpu_count=cpu_count,
            hardware_tier=HardwareTier.MOCK_DEV,
            recommended_features=("image_t2i", "image_edit", "video_flash_fl2va"),
        )

    assert torch_mod is not None
    props = torch_mod.cuda.get_device_properties(0)
    device_name = str(props.name)
    sm_major = int(props.major)
    sm_minor = int(props.minor)
    total_vram_gb = round(float(props.total_memory) / (1024**3), 2)
    usable_vram_gb = round(max(total_vram_gb - settings.vram_headroom_gb, 4.0), 2)
    usable_ram_gb = round(host_total_ram_gb * settings.ram_redline_ratio, 2)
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
    """与 Tela 独立对比使用相同的整卡口径，包含其他进程和 CUDA 上下文。"""
    result = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    return int(result.strip())


def sample_live_memory(cuda_available: bool) -> LiveMemoryTelemetry:
    """采集实时 CUDA 显存与宿主机系统内存占用。"""
    vm = psutil.virtual_memory()
    ram_used_gb = round(vm.used / (1024**3), 2)
    ram_available_gb = round(vm.available / (1024**3), 2)

    if not cuda_available:
        return LiveMemoryTelemetry(
            vram_allocated_gb=0.0,
            vram_reserved_gb=0.0,
            ram_used_gb=ram_used_gb,
            ram_available_gb=ram_available_gb,
        )

    torch_mod = _import_torch()
    if torch_mod is None or not torch_mod.cuda.is_available():
        return LiveMemoryTelemetry(
            vram_allocated_gb=0.0,
            vram_reserved_gb=0.0,
            ram_used_gb=ram_used_gb,
            ram_available_gb=ram_available_gb,
        )

    vram_allocated_gb = round(float(torch_mod.cuda.memory_allocated(0)) / (1024**3), 2)
    vram_reserved_gb = round(float(torch_mod.cuda.memory_reserved(0)) / (1024**3), 2)
    return LiveMemoryTelemetry(
        vram_allocated_gb=vram_allocated_gb,
        vram_reserved_gb=vram_reserved_gb,
        ram_used_gb=ram_used_gb,
        ram_available_gb=ram_available_gb,
    )
