from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from h3_combo.acceleration import ResolvedAccelerationPlan
from h3_combo.catalog import FeatureSpec
from h3_combo.scheduler.queue import JobContext, ProgressReporter


@dataclass(slots=True)
class RunnerContext:
    """传递给各模型家族推理执行器的统一上下文。"""

    ctx: JobContext
    spec: FeatureSpec
    plan: ResolvedAccelerationPlan
    primary_entry: Any
    transformer: Any
    isolate_h3_phases: bool
    steps: int
    guidance_scale: float
    seed: int
    prompt: str
    negative_prompt: str
    loras_payload: Any
    dtype: Any
    plan_summary: str
    png_meta: dict[str, str]
    report: ProgressReporter
    torch_mod: Any
    creativity: float = 0.0


@dataclass(slots=True)
class RunnerResult:
    """模型执行器返回结果及待统一清理的管线/LoRA 句柄。"""

    artifacts: list[Path]
    active_pipe: Any = None
    mounted_loras: list[str] | None = None
    transformer: Any = None


__all__ = ["RunnerContext", "RunnerResult"]
