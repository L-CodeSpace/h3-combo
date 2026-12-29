"""把独立对比结果收进现有任务目录，只发布校验过的媒体和报告。"""

from __future__ import annotations

import re
import tempfile
import threading
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from h3_combo.benchmark import COMPARISONS, new_report
from h3_combo.benchmark_compare import ManagedRun, _save, compare
from h3_combo.benchmark_recipes import VideoRecipe, recipe_ids
from h3_combo.config import HardwareProfile
from h3_combo.scheduler.history_store import hash_file_sha256
from h3_combo.scheduler.queue import BenchmarkResult


def _public_error(error: object) -> str:
    # 下载异常可能含临时签名 URL，报告无需保存这些参数。
    return re.sub(r"https?://\S+|hf_[a-zA-Z0-9]{20,}", "[已隐藏]", str(error))[:1500]


def _collect_media(report: dict[str, Any], work: Path, output: Path) -> list[Path]:
    media = []
    allowed = (
        recipe_ids(len(report["combinations"]))
        if report["profile"] == "custom"
        else COMPARISONS[report["profile"]]
    )
    for group in report.get("groups", []):
        case = group["case"]
        if "error" in group:
            group["error"] = _public_error(group["error"])
        for row in group["results"]:
            name = row.get("output")
            if not name:
                continue
            if case not in allowed or not re.fullmatch(r"\d{2}-output\.(?:mp4|png)", name):
                raise ValueError("未知的对比测试产物")
            source = work / case / name
            if source.is_symlink() or hash_file_sha256(source) != row["sha256"]:
                raise ValueError(f"{case} 组成片摘要不符")
            target = source.replace(output / f"{case}-{name}")
            row["output"] = target.name
            media.append(target)
    return media


def run_comparison(
    profile: str,
    runs: int,
    hardware: HardwareProfile,
    output: Path,
    cancel: threading.Event,
    notify: Callable[[int, str, float | None], None],
    *,
    prompt_mode: str,
    prompts: tuple[str, ...] | None,
    combinations: tuple[VideoRecipe, ...] | None = None,
    resolution: str | None = None,
) -> BenchmarkResult:
    report = new_report(profile)
    report["hardware"] = hardware.model_dump(mode="json")
    report["prompt_mode"] = prompt_mode
    if combinations:
        report["combinations"] = [recipe.model_dump() for recipe in combinations]
        report["resolution"] = resolution
    if prompts is not None:
        report["prompts"] = prompts
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        try:
            compare(None, report, work, runs, managed=ManagedRun(cancel, notify))
        except Exception as exc:
            report.update(passed=False, error=_public_error(f"{type(exc).__name__} {exc}"))
        notify(
            sum(s["valid"] for s in report.get("summary", [])), "正在核对成片摘要并打包报告", None
        )
        artifacts = _collect_media(report, work, output)
        if cancel.is_set():
            report.update(passed=False, cancelled=True, error="对比测试已取消")
        if (work / "summary.csv").is_file():
            artifacts.append((work / "summary.csv").replace(output / "summary.csv"))
        _save(output / "report.json", report)
        artifacts.append(output / "report.json")
        bundle = output / "benchmark.zip"
        with zipfile.ZipFile(bundle, "w") as archive:
            for path in artifacts:
                archive.write(path, arcname=path.name)
        artifacts.append(bundle)
    metrics: dict[str, Any] = {
        key: report[key]
        for key in (
            "profile",
            "runs",
            "prompt_mode",
            "passed",
            "summary",
            "paired",
            "stacking",
            "resolution",
            "combinations",
        )
        if key in report
    }
    error = None if report["passed"] else report.get("error", "对比测试未完成")
    return BenchmarkResult(artifacts, metrics, error)
