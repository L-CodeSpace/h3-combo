"""Colab P0：按组串行运行可独立释放的 CUDA 基线和 Tela，对比同种子的完整成片。"""

from __future__ import annotations

import csv
import importlib
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

import httpx
import psutil

from h3_combo.benchmark import COMPARISONS, _check_idle, _run, comparison_inputs
from h3_combo.benchmark_recipes import VideoRecipe, recipe_ids, stacking_results
from h3_combo.tela_assets import prepare_runtime
from h3_combo.tela_benchmark import run_native

BASELINES = {"A": "flash-480p", "B": "flash-720p", "C0": "pruned-turbo", "I0": "h3-image"}
LABELS = {
    "A": "HyperFlow 14B 480p · 4 步",
    "B": "HyperFlow 14B 720p · 6 步",
    "C0": "Diffusers Pruned 20B + Turbo 4 步",
    "C": "Tela INT8 + Turbo 4 步",
    "D": "Tela W4A8 + Turbo 4 步",
    "E0": "Tela INT8 + AnyFlow2 6 步 · Dense",
    "E": "Tela INT8 + AnyFlow2 6 步 · Spark",
    "S": "Tela INT8 + AnyFlow2 4 步 · Spark · W4A8 文本编码器",
    "F": "Tela INT8 + AnyFlow2 6 步 · Spark + Spectral",
    "G": "Tela pi-H3 DWD 2 步",
    "H": "Tela pi-H3 DWD 4 步",
    "I0": "Diffusers H3-Image 1K",
    "I": "Tela H3-Image 1K",
}


def _save(path: Path, report: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _check_service(client: httpx.Client) -> dict[str, Any]:
    status = client.get("/system/status").raise_for_status().json()
    if status["hardware"]["effective_engine"] != "cuda":
        raise RuntimeError("对比测试需要真实 CUDA 环境")
    _check_idle(status)
    features = client.get("/models/budget").raise_for_status().json()["features"]
    if any(f["state"] != "UNLOADED" for f in features):
        raise RuntimeError("P0 需要空闲且未加载模型的独立环境，未卸载工作台模型。")
    return dict(status["hardware"])


@contextmanager
def _measure_calls(owner: Any, method: str, durations: list[float]) -> Iterator[None]:
    # 仅在独立基线进程观测外部调用的墙钟，不在业务服务挂钩，也不插入 CUDA 同步。
    original = getattr(owner, method)

    @wraps(original)
    def timed(*args: Any, **kwargs: Any) -> Any:
        start = time.monotonic()
        result = original(*args, **kwargs)
        durations.append(round(time.monotonic() - start, 5))
        return result

    setattr(owner, method, timed)
    try:
        yield
    finally:
        setattr(owner, method, original)


def _baseline(
    report: dict[str, Any],
    folder: Path,
    runs: int,
    root: Path,
    check_idle: Callable[[], None],
    checkpoint: Callable[[], None],
) -> None:
    # 进程内运行真实应用与任务队列，不复用或清空工作台的模型和产物。
    from fastapi.testclient import TestClient

    from h3_combo.config import AppSettings, EngineMode
    from h3_combo.server import create_app

    if "recipe" in report:
        recipe = VideoRecipe.model_validate(report["recipe"])
        report["profile"] = "flash-" + report["resolution"]
        report["recipe_steps"] = recipe.steps
    else:
        report["profile"] = BASELINES[report["case"]]
    settings = AppSettings(
        engine_mode=EngineMode.CUDA,
        output_dir=root / "output",
        upload_dir=root / "upload",
        log_file=root / "worker.log",
        preload_features="",
        prompt_llm_config_path=root / "prompt.json",
    )
    engine = importlib.import_module("h3_combo.pipelines.cuda_engine")
    decoders = importlib.import_module("diffusers.modular_pipelines.minimax_h3.decoders")
    calls: dict[str, list[float]] = {"fetch": [], "video_decode": [], "audio_decode": []}
    report["call_wall_s"] = calls
    with (
        _measure_calls(engine, "download_hf_component_with_progress", calls["fetch"]),
        _measure_calls(decoders.MiniMaxH3VideoDecodeStep, "__call__", calls["video_decode"]),
        _measure_calls(decoders.MiniMaxH3AudioDecodeStep, "__call__", calls["audio_decode"]),
        TestClient(create_app(settings)) as client,
    ):
        _run(client, report, folder, runs, check_idle=check_idle, checkpoint=checkpoint)
    if calls["fetch"]:
        report["fetch_s"] = round(sum(calls["fetch"]), 4)


def _worker(case: str, folder: Path, runs: int, binary: Path, url: str) -> None:
    report: dict[str, Any] = {"case": case, "passed": False, "results": []}

    def checkpoint() -> None:
        if len(report["results"]) == runs and report["results"][-1].get("output"):
            report.setdefault("_media_done", time.monotonic())
        _save(folder / "worker.json", report)

    try:
        report.update(json.loads((folder / "inputs.json").read_text(encoding="utf-8")))
        with (
            tempfile.TemporaryDirectory() as tmp,
            httpx.Client(base_url=url, timeout=10, trust_env=False) as client,
        ):

            def check_idle() -> None:
                if url:
                    _check_service(client)

            check_idle()
            root = Path(tmp)
            if case in BASELINES or report.get("recipe", {}).get("model") == "hyperflow":
                _baseline(report, folder, runs, root, check_idle, checkpoint)
            else:
                run_native(binary, root / "models", report, folder, runs, check_idle, checkpoint)
    except Exception as exc:
        report.update(passed=False, error=f"{type(exc).__name__} {exc}")
        raise
    finally:
        checkpoint()


@dataclass
class ManagedRun:
    cancel: threading.Event
    notify: Callable[[int, str, float | None], None]
    completed: int = 0
    group_label: str = ""

    def check(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("对比测试已取消")

    def monitor(self, cmd: list[str], path: Path, timeout: int) -> int:
        self.check()
        deadline = time.monotonic() + timeout
        last = ""
        # 子进程可能在原生推理或下载中阻塞。取消时回收整组和隔离的临时目录。
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.Popen(cmd, start_new_session=True, env={**os.environ, "TMPDIR": tmp})
            try:
                while proc.poll() is None:
                    self.cancel.wait(0.5)
                    self.check()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("测试组超时")
                    if not path.is_file():
                        continue
                    checkpoint = json.loads(path.read_text(encoding="utf-8"))
                    rows = checkpoint["results"]
                    valid = sum(bool(row.get("output")) for row in rows)
                    stage = checkpoint.get("stage", "准备模型")
                    message = f"{self.group_label} · {stage}"
                    if last != message:
                        last = message
                        self.notify(
                            self.completed + valid, message, checkpoint.get("stage_progress")
                        )
                return proc.returncode
            finally:
                if proc.poll() is None:
                    with suppress(ProcessLookupError):
                        if sys.platform == "win32":
                            proc.kill()
                        else:
                            os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def _run_group(
    group: dict[str, Any],
    folder: Path,
    runs: int,
    binary: Path,
    url: str,
    managed: ManagedRun | None = None,
) -> None:
    # 即使原生库崩溃或被 OOM Killer 终止，父进程仍能导出此前每一轮的成片和指标。
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "h3_combo.benchmark_compare",
        group["case"],
        str(folder),
        str(runs),
        str(binary),
        url,
    ]
    path = folder / "worker.json"
    try:
        timeout = 3600 * (runs + 2)
        if managed:
            code = managed.monitor(cmd, path, timeout)
        else:
            code = subprocess.run(cmd, timeout=timeout, check=False).returncode
    finally:
        if path.is_file():
            group.update(json.loads(path.read_text(encoding="utf-8")))
            if (done := group.pop("_media_done", None)) is not None:
                group["release_s"] = round(time.monotonic() - done, 4)
            path.unlink()
    if code or not group["passed"]:
        raise RuntimeError(group.get("error") or f"测试进程异常退出 {code}")
    if len(group["results"]) != runs or any(not row.get("output") for row in group["results"]):
        raise RuntimeError("未收齐所有轮次的成片")


@contextmanager
def _sample_memory(report: dict[str, Any]) -> Iterator[None]:
    stop = threading.Event()

    def sample() -> None:
        peak_gpu = peak_ram = count = 0
        try:
            while not stop.is_set():
                gpu = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        "0",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                )
                peak_gpu = max(peak_gpu, int(gpu.strip()))
                ram = psutil.virtual_memory()
                peak_ram = max(peak_ram, ram.total - ram.available)
                count += 1
                stop.wait(0.5)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            report["memory_warning"] = str(exc)
        finally:
            if count:
                report.update(
                    device_peak_gib=round(peak_gpu / 1024, 3),
                    host_peak_gib=round(peak_ram / 2**30, 3),
                    samples=count,
                )

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _summarize(report: dict[str, Any], directory: Path) -> None:
    summary = []
    warm: dict[str, float] = {}
    cache_hits: dict[str, list[bool | None]] = {}
    for group in report["groups"]:
        case = group["case"]
        results = group["results"]
        metrics = [r["metrics"] for r in results if r.get("output")]
        times = [m["elapsed_s"] for m in metrics]
        if group["passed"] and len(times) > 1:
            warm[case] = round(statistics.median(times[1:]), 4)
            cache_hits[case] = [m.get("cache_hit") for m in metrics[1:]]
        first = metrics[0].get("stage_wall_s", {}) if metrics else {}
        summary.append(
            {
                "case": case,
                "name": group["name"] if "recipe" in group else LABELS[case],
                "prompt_mode": report.get("prompt_mode"),
                "passed": group["passed"],
                "valid": len(times),
                "fetch_s": group.get("fetch_s"),
                "load_s": group.get("load_s"),
                "release_s": group.get("release_s"),
                "total_s": group.get("total_s"),
                "first_s": times[0] if times else None,
                "first_encode_s": first.get("encode"),
                "first_dit_s": first.get("dit", first.get("denoise")),
                "first_decode_s": first.get("decode"),
                "first_mux_s": first.get("mux"),
                "warm_median_s": warm.get(case),
                "device_peak_gib": group.get("device_peak_gib"),
                "host_peak_gib": group.get("host_peak_gib"),
            }
        )
    report["summary"] = summary
    if report.get("combinations"):
        report["stacking"] = stacking_results(report["groups"])
    # 仅同一套权重和相同采样设置的开关对照允许给出相对耗时。
    report["paired"] = [
        {
            "base": base,
            "case": case,
            "option": option,
            "warm_time_saved_pct": round((1 - warm[case] / warm[base]) * 100, 2),
        }
        for base, case, option in (("E0", "E", "Spark"), ("E", "F", "Spectral"))
        if warm.get(base) and warm.get(case) and cache_hits[base] == cache_hits[case]
    ]
    with (directory / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def compare(
    client: httpx.Client | None,
    report: dict[str, Any],
    directory: Path,
    runs: int,
    *,
    managed: ManagedRun | None = None,
) -> None:
    recipes = [VideoRecipe.model_validate(v) for v in report.get("combinations", [])]
    cases = recipe_ids(len(recipes)) if recipes else COMPARISONS[report["profile"]]
    mode = report.setdefault("prompt_mode", "varied")
    inputs = comparison_inputs(report, runs)
    report.update(
        groups=[], planned=cases, runs=runs, inputs=inputs, seeds=[item["seed"] for item in inputs]
    )
    if client is not None:
        report["hardware"] = _check_service(client)
    elif managed is None:
        raise ValueError("对比测试需要工作台状态检查或队列独占执行")
    if managed:
        managed.check()
        managed.notify(0, "正在准备并校验对比环境", None)
    if sys.platform != "linux":
        raise RuntimeError("对比测试需要 Linux x86_64 CUDA 运行时")
    root = Path.home() / ".cache/h3-combo/tela"
    root.mkdir(parents=True, exist_ok=True)
    lock = importlib.import_module("fcntl")
    with (root / "benchmark.lock").open("a") as handle:
        lock.flock(handle, lock.LOCK_EX | lock.LOCK_NB)
        binary = Path()
        if not recipes or any(recipe.model != "hyperflow" for recipe in recipes):
            binary = prepare_runtime(root, report, check_cancel=managed.check if managed else None)
        for position, case in enumerate(cases, 1):
            recipe = recipes[position - 1] if recipes else None
            name = recipe.label if recipe else LABELS[case]
            spec: dict[str, Any] = {}
            if recipe:
                spec.update(recipe=recipe.model_dump(), resolution=report["resolution"])
            if client is not None:
                _check_service(client)
            if managed:
                managed.check()
                managed.group_label = f"第 {position}/{len(cases)} 组 · {case} {name}"
                managed.notify(managed.completed, f"{managed.group_label} · 准备模型", None)
            print(f"\n=== {case} · {name} ===", flush=True)
            folder = directory / case
            folder.mkdir()
            _save(folder / "inputs.json", {"prompt_mode": mode, "inputs": inputs, **spec})
            group: dict[str, Any] = {
                "case": case,
                "name": name,
                **spec,
                "passed": False,
                "results": [],
            }
            report["groups"].append(group)
            start = time.monotonic()
            try:
                with _sample_memory(group):
                    _run_group(
                        group, folder, runs, binary, str(client.base_url) if client else "", managed
                    )
                if client is not None:
                    _check_service(client)
            except Exception as exc:
                group.update(passed=False, error=f"{type(exc).__name__} {exc}")
                print(f"{case} 失败 · {group['error']}", flush=True)
            finally:
                (folder / "inputs.json").unlink(missing_ok=True)
                group["total_s"] = round(time.monotonic() - start, 3)
                _summarize(report, directory)
                _save(directory / "report.json", report)
                if managed:
                    summary = report["summary"][-1]
                    managed.completed += summary["valid"]
                    message = f"{case} · 已校验 {summary['valid']}/{runs} 轮"
                    if group["passed"]:
                        message += f" · 首轮 {summary['first_s']}s"
                        if summary["warm_median_s"] is not None:
                            message += f" · 热跑中位 {summary['warm_median_s']}s"
                    else:
                        message += " · 测试组未完成，详见报告"
                    managed.notify(managed.completed, message, None)
                    managed.check()
    failed = [g["case"] for g in report["groups"] if not g["passed"]]
    if failed:
        raise RuntimeError(f"未通过的测试组 {', '.join(failed)}，已保留可用成片和分组错误。")
    report["passed"] = True


if __name__ == "__main__":
    _worker(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])
