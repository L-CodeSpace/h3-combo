"""Colab 本机端到端基准及独立 Tela 对照。不修改服务配置或卸载已有模型。"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from h3_combo.pipelines.media_io import align_h3_num_frames, align_wan_num_frames

PROFILES = {
    "flash-480p": ("video_flash_fl2va", 832, 480, "480p", 4),
    "flash-720p": ("video_flash_fl2va", 1280, 768, "720p", 6),
    "wan-480p": ("video_wan22_t2v_a14b", 832, 480, "480p", 4),
    "h3-image": ("image_t2i", 1024, 1024, "1k", 6),
}
COMPARISONS = {
    "tela-quick": ("A", "C"),
    "tela-480p": ("A", "C", "D"),
    "tela-720p": ("B", "E0", "E", "F"),
    "tela-dwd": ("A", "G", "H"),
    "tela-image": ("I0", "I"),
    "tela-turbo": ("C0", "C"),
    "tela-all": ("A", "B", "C", "D", "E0", "E", "F", "G", "H", "I0", "I", "C0"),
}
PROFILE_NAMES = (*PROFILES, *COMPARISONS)
PROMPT = (
    "At dawn a small blue sailboat drifts across a calm lake beneath snow-capped peaks. "
    "The camera slowly pans right, soft mist, reflections ripple in golden light, "
    "natural sound of waves and distant birds."
)


def _inspect(data: bytes, width: int, height: int, fps: int) -> dict[str, Any]:
    if not fps:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.format != "PNG" or image.size != (width, height):
                raise ValueError(f"图像格式或尺寸异常 {image.format} {image.size}")
        return {"width": width, "height": height}

    av = importlib.import_module("av")
    frames = samples = rate = channels = 0
    with av.open(io.BytesIO(data)) as container:
        video = container.streams.video[0]
        if video.average_rate != fps:
            raise ValueError(f"视频帧率异常 {video.average_rate}")
        for frame in container.decode():
            if isinstance(frame, av.VideoFrame):
                if (frame.width, frame.height) != (width, height):
                    raise ValueError(f"视频分辨率异常 {frame.width} × {frame.height}")
                frames += 1
            elif isinstance(frame, av.AudioFrame):
                samples += frame.samples
                rate = frame.sample_rate
                channels = len(frame.layout.channels)
    expected = align_h3_num_frames(5) if fps == 24 else align_wan_num_frames(5)
    if frames != expected:
        raise ValueError(f"解码帧数异常，预期 {expected}，实得 {frames}")
    if fps == 24 and (
        rate != 32000 or channels != 2 or not samples or abs(samples / rate - frames / fps) > 0.2
    ):
        raise ValueError(f"H3 音轨异常 {rate} Hz / {channels} 声道 / {samples} 采样")
    return {
        "width": width,
        "height": height,
        "frames": frames,
        "fps": fps,
        "video_s": round(frames / fps, 4),
        "audio_hz": rate,
        "channels": channels,
        "audio_s": round(samples / rate, 4) if rate else None,
    }


def _check_idle(status: dict[str, Any]) -> None:
    queue = status["queue"]
    activity = status["activity"]
    if (
        queue["total_queued"]
        or queue["running_feature"]
        or activity.get("loader")
        or activity.get("prefetch")
    ):
        raise RuntimeError("当前有排队、推理或加载任务，请空闲后再测试。")


def _run(
    client: Any,
    report: dict[str, Any],
    directory: Path,
    runs: int,
    *,
    check_idle: Callable[[], None] | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> None:
    def get(path: str) -> Any:
        return client.get(path).raise_for_status().json()

    def post(path: str, body: dict[str, Any]) -> Any:
        response = client.post(path, json=body)
        if response.status_code >= 400:
            raise RuntimeError(f"{path} HTTP {response.status_code} {response.text[:500]}")
        return response.json()

    status = get("/system/status")
    report["hardware"] = hardware = status["hardware"]
    if hardware["effective_engine"] != "cuda":
        raise RuntimeError("需要真实 CUDA 环境，仿真引擎不生成性能成绩。")
    _check_idle(status)
    report["acceleration"] = config = get("/acceleration")["config"]
    if not config["enable_prompt_cache"]:
        raise RuntimeError("本次测试需要已开启提示词缓存。")
    turbo = report["profile"] == "pruned-turbo"
    if turbo:
        feature, width, height, quality, steps = ("video_pruned_fl2va", 832, 480, "480p", 4)
    else:
        feature, width, height, quality, steps = PROFILES[report["profile"]]
    fps = 24
    if feature == "image_t2i":
        fps = 0
    elif "wan22" in feature:
        fps = 16
    load = {"feature_id": feature, "quality_preset": quality, "video_duration_sec": 5}
    plan = post("/models/smart-load/plan", load)
    report["budget"] = plan["after_budget"]
    report["already_ready"] = plan["already_ready"]
    if not plan["executable"]:
        raise RuntimeError("预算不足 " + " ".join(plan["warnings"]))
    if any(a["kind"] in ("UNLOAD_TO_DISK", "DRAIN_AND_UNLOAD") for a in plan["actions"]):
        raise RuntimeError("测试需要卸载其它模型，已停止。请在空闲独立环境运行。")

    print(f"设备 {hardware['device_name']} · 方案 {report['profile']} · {runs} 轮", flush=True)
    started = time.monotonic()
    if not plan["already_ready"]:
        post("/models/smart-load/execute", load)
        while True:
            item = next(x for x in get("/models/budget")["features"] if x["feature_id"] == feature)
            if item["state"] in ("LOADED_VRAM", "LOADED_RAM"):
                break
            activity = get("/system/activity")
            if item["state"] == "UNLOADED" and activity.get("last_error"):
                raise RuntimeError(activity["last_error"])
            if time.monotonic() - started > 3600:
                raise TimeoutError("模型加载超过一小时，已停止等待，未取消后台加载。")
            print(f"\r{activity['headline'][:120]:120}", end="", flush=True)
            time.sleep(3)
    report["load_s"] = round(time.monotonic() - started, 3)
    print(f"\n加载等待 {report['load_s']} 秒，包含可能的首次权重下载。", flush=True)
    body: dict[str, Any] = {
        "model_variant": feature,
        "prompt": PROMPT,
        "width": width,
        "height": height,
        "quality_preset": quality,
        "steps": steps,
    }
    if fps:
        body.update(duration_sec=5, generate_audio=fps == 24, wan_lightning=fps == 16)
    if turbo:
        from h3_combo.server.lora_presets import BUILTIN_LORA_PRESETS

        preset = next(p for p in BUILTIN_LORA_PRESETS if p.id == "h3-turbo-4step")
        body.update(
            guidance_scale=1.0,
            loras=[
                {
                    "repo_or_path": preset.repo_or_path,
                    "weight_name": preset.weight_name,
                    "scale": preset.default_scale,
                }
            ],
        )
    report["request"] = body
    endpoint = "/jobs/video/generate" if fps else "/jobs/image/generate"
    filename = "output.mp4" if fps else "output.png"
    for i in range(runs):
        if check_idle:
            check_idle()
        _check_idle(get("/system/status"))
        seed = 1729 + i
        start = time.monotonic()
        job_id = post(endpoint, dict(body, seed=seed))["job_id"]
        row: dict[str, Any] = {"round": i + 1, "seed": seed, "job_id": job_id}
        report["results"].append(row)
        if checkpoint:
            checkpoint()
        print(f"第 {i + 1} 轮 · seed {seed} · {job_id}", flush=True)
        while True:
            job = get(f"/jobs/{job_id}")
            if job["status"] not in ("queued", "running"):
                break
            if checkpoint:
                stage = f"{job['stage']} {job['step']}/{job['total_steps']}"
                if row.get("stage") != stage:
                    row["stage"] = stage
                    checkpoint()
            if time.monotonic() - start > 3600:
                raise TimeoutError(f"任务 {job_id} 等待超时，未取消或重复提交。")
            print(
                f"\r{job['stage']} {job['step']}/{job['total_steps']}  {job['message'][:70]:70}",
                end="",
                flush=True,
            )
            time.sleep(1)
        row.pop("stage", None)
        row.update(status=job["status"], request_wall_s=round(time.monotonic() - start, 3))
        row["metrics"] = m = job.get("metrics", {})
        if m.get("attention"):
            print(
                f"注意力后端 {m.get('attention_requested', 'auto')} → "
                f"{m.get('attention_planned', '未知')} → {m['attention']}",
                m.get("attention_processors", {}),
                flush=True,
            )
            if m.get("attention_low_noise"):
                print("低噪专家注意力", m["attention_low_noise"], flush=True)
            for note in (*m.get("attention_notes", ()), *m.get("attention_low_noise_notes", ())):
                print("后端诊断", note, flush=True)
        if m.get("dit_prepare_s"):
            print("DiT 去噪前准备分项（秒）", m["dit_prepare_s"], flush=True)
        if job["status"] != "completed":
            raise RuntimeError(job.get("error") or job["message"])
        if m.get("engine") != "cuda" or not m.get("elapsed_s"):
            raise RuntimeError("服务缺少 CUDA 指标，请确认安装并启动了本次构建。")
        meta = next(a for a in job["artifacts"] if a["filename"] == filename)
        data = client.get(f"/jobs/{job_id}/artifacts/{filename}").raise_for_status().content
        if len(data) != meta["size_bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError("成片大小或文件摘要校验失败。")
        row["media"] = _inspect(data, width, height, fps)
        output_name = f"{i + 1:02d}-{filename}"
        (directory / output_name).write_bytes(data)
        row["output"] = output_name
        row["sha256"] = meta["sha256"]
        row["relative_to_first"] = round(
            report["results"][0]["metrics"]["elapsed_s"] / m["elapsed_s"], 3
        )
        print(
            f"\n推理 {m['elapsed_s']} 秒 · 峰值分配 {m['peak_allocated_gib']} GiB · "
            f"缓存命中 {m['prompt_cache_hits']} · 相对首轮 {row['relative_to_first']} 倍",
            flush=True,
        )
        print("阶段墙钟秒数", m["stage_wall_s"], flush=True)
        if checkpoint:
            checkpoint()
        if i and not turbo and not m["prompt_cache_hits"]:
            raise RuntimeError("相同提示词换种子后未命中缓存，请检查模型与流水线。")
    report["passed"] = True


def new_report(profile: str) -> dict[str, Any]:
    dependencies: dict[str, str | None] = {}
    for name in ("h3-combo", "diffusers", "torch", "torchao", "peft", "av", "hyperflow-h3-flash"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return {
        "profile": profile,
        "versions": dependencies,
        "passed": False,
        "results": [],
    }


def benchmark(client: Any, profile: str, output: Path, runs: int = 2) -> Path:
    directory = output / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True)
    report_path = directory / "report.json"
    report = new_report(profile)
    try:
        if profile in COMPARISONS:
            from h3_combo.benchmark_compare import compare

            compare(client, report, directory, runs)
        else:
            _run(client, report, directory, runs)
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__} {exc}"
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n测试报告 {report_path}", flush=True)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--profile", choices=PROFILE_NAMES, default="flash-480p")
    parser.add_argument("--runs", type=int, choices=(2, 3, 4, 5), default=2)
    parser.add_argument("--output", type=Path, default=Path("/content/h3_benchmarks"))
    args = parser.parse_args()
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", timeout=120, trust_env=False
    ) as client:
        benchmark(client, args.profile, args.output, args.runs)


if __name__ == "__main__":
    main()
