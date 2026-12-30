"""纯 Tela 多组合隔离对照运行器（独立 CUDA 子进程逐组执行并回收显存）。"""

from __future__ import annotations

import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from h3_combo.benchmark import COMPARISONS, comparison_inputs
from h3_combo.benchmark_recipes import recipe_ids, stacking_results
from h3_combo.config import device_used_mib
from h3_combo.tela_assets import prepare_runtime
from h3_combo.tela_benchmark import run_native

LABELS = {
    "C": "Tela INT8 + Turbo 4 步",
    "D": "Tela W4A8 + Turbo 4 步",
    "E0": "Tela INT8 + AnyFlow2 6 步 · Dense",
    "E": "Tela INT8 + AnyFlow2 6 步 · Spark",
    "S": "Tela INT8 + AnyFlow2 4 步 · Spark · W4A8 编码器",
    "F": "Tela INT8 + AnyFlow2 6 步 · Spark + Spectral",
    "G": "Tela pi-H3 1.5 DWD 2 步",
    "H": "Tela pi-H3 1.5 DWD 4 步",
    "P4": "Tela pi-H3 1.5 VAE FP16 4 步",
    "I": "Tela H3-Image 1K (PDD 6 步)",
    "ID": "Tela Ideogram 4.6 1K (Euler 12 步)",
}


def _save(path: Path, report: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _worker(case: str, folder: Path, runs: int, binary: Path) -> None:
    report: dict[str, Any] = {"case": case, "passed": False, "results": []}

    def checkpoint() -> None:
        if len(report["results"]) == runs and report["results"][-1].get("output"):
            report.setdefault("_media_done", time.monotonic())
        _save(folder / "worker.json", report)

    try:
        report.update(json.loads((folder / "inputs.json").read_text(encoding="utf-8")))
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            models.mkdir()
            run_native(binary, models, report, folder, runs, lambda: None, checkpoint)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _save(folder / "worker.json", report)


@dataclass(frozen=True)
class ManagedRun:
    cancel: threading.Event
    notify: Callable[[int, str, float | None], None]


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    with suppress(OSError):
        if sys.platform != "win32":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    with suppress(subprocess.SubprocessError):
        proc.wait(timeout=10)


def _run_group(
    case: str,
    folder: Path,
    runs: int,
    binary: Path,
    *,
    managed: ManagedRun | None,
    done_base: int,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-c",
        (
            "from pathlib import Path; "
            "from h3_combo.benchmark_compare import _worker; "
            f"_worker({case!r}, Path({str(folder)!r}), {runs}, Path({str(binary)!r}))"
        ),
    ]
    proc = subprocess.Popen(cmd, start_new_session=True)
    peak_vram = 0
    peak_rss = 0
    try:
        while proc.poll() is None:
            if managed and managed.cancel.is_set():
                _kill_tree(proc)
                raise InterruptedError("对比测试已取消")
            with suppress(OSError, subprocess.SubprocessError, ValueError):
                peak_vram = max(peak_vram, device_used_mib())
            with suppress(psutil.Error):
                p = psutil.Process(proc.pid)
                rss = p.memory_info().rss + sum(
                    c.memory_info().rss for c in p.children(recursive=True)
                )
                peak_rss = max(peak_rss, rss)
            worker_file = folder / "worker.json"
            if managed and worker_file.is_file():
                with suppress(OSError, ValueError):
                    snap = json.loads(worker_file.read_text(encoding="utf-8"))
                    valid = sum(
                        1 for r in snap.get("results", []) if r.get("status") == "completed"
                    )
                    stage = snap.get("stage") or f"正在运行 {case} 组..."
                    managed.notify(
                        done_base + valid, f"[{case}] {stage}", snap.get("stage_progress")
                    )
            time.sleep(0.5)
    finally:
        _kill_tree(proc)

    worker_file = folder / "worker.json"
    if not worker_file.is_file():
        return {"case": case, "passed": False, "error": "子进程异常退出，未产出报告", "results": []}
    result: dict[str, Any] = json.loads(worker_file.read_text(encoding="utf-8"))
    result["peak_vram_mib"] = peak_vram
    result["peak_rss_mib"] = round(peak_rss / 2**20, 1)
    return result


def _summarize(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for g in groups:
        valid_rows = [r for r in g.get("results", []) if r.get("status") == "completed"]
        elapsed = [float(r["metrics"]["elapsed_s"]) for r in valid_rows if "metrics" in r]
        summary.append(
            {
                "case": g["case"],
                "label": g.get("label") or LABELS.get(g["case"], g["case"]),
                "passed": bool(g.get("passed")),
                "valid": len(valid_rows),
                "mean_s": round(statistics.mean(elapsed), 3) if elapsed else None,
                "median_s": round(statistics.median(elapsed), 3) if elapsed else None,
                "peak_vram_mib": g.get("peak_vram_mib"),
                "peak_rss_mib": g.get("peak_rss_mib"),
                "load_s": g.get("load_s"),
                "fetch_s": g.get("fetch_s"),
                "error": g.get("error"),
            }
        )
    return summary


def _write_csv(path: Path, summary: list[dict[str, Any]]) -> None:
    if not summary:
        return
    fields = list(summary[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)


def compare(
    _url: str | None,
    report: dict[str, Any],
    work: Path,
    runs: int,
    *,
    managed: ManagedRun | None = None,
) -> dict[str, Any]:
    root = Path.home() / ".cache/h3-combo/tela"
    root.mkdir(parents=True, exist_ok=True)
    binary = prepare_runtime(
        root,
        report,
        check_cancel=(
            (lambda: (_ for _ in ()).throw(InterruptedError("已取消")))
            if managed and managed.cancel.is_set()
            else None
        ),
    )

    inputs = comparison_inputs(report, runs)
    report["runs"] = runs
    report["inputs"] = inputs

    combinations = report.get("combinations")
    if combinations:
        cases = list(recipe_ids(len(combinations)))
    else:
        cases = list(COMPARISONS[report["profile"]])

    groups: list[dict[str, Any]] = []
    done_count = 0
    for idx, case in enumerate(cases):
        if managed and managed.cancel.is_set():
            break
        folder = work / case
        folder.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "inputs": inputs,
            "prompt_mode": report.get("prompt_mode", "varied"),
        }
        if combinations:
            payload["recipe"] = combinations[idx]
            payload["resolution"] = report.get("resolution", "720p")
        _save(folder / "inputs.json", payload)
        group = _run_group(case, folder, runs, binary, managed=managed, done_base=done_count)
        if combinations:
            group["recipe"] = combinations[idx]
        groups.append(group)
        done_count += sum(1 for r in group.get("results", []) if r.get("status") == "completed")

    report["groups"] = groups
    report["summary"] = _summarize(groups)
    if combinations:
        report["stacking"] = stacking_results(groups)
    report["passed"] = bool(groups) and all(g.get("passed") for g in groups)
    _write_csv(work / "summary.csv", report["summary"])
    return report
