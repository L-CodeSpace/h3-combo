"""纯 Tela 端到端基准校验工具与固定对比方案定义。"""

from __future__ import annotations

import importlib
import io
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from PIL import Image

from h3_combo.pipelines.media_io import align_h3_num_frames

COMPARISONS: dict[str, tuple[str, ...]] = {
    "tela-pih3": ("P4", "H", "G", "S"),
    "tela-480p": ("C", "D", "G", "H"),
    "tela-720p": ("E0", "E", "F", "P4"),
    "tela-dwd": ("P4", "H", "G"),
    "tela-image": ("I", "ID"),
    "tela-all": ("C", "D", "E0", "E", "F", "G", "H", "P4", "S", "I", "ID"),
}
PROFILE_NAMES = tuple(COMPARISONS.keys())


def default_runs(profile: str, prompt_mode: str = "varied") -> int:
    return 1 if profile in ("tela-pih3", "custom") and prompt_mode == "varied" else 2


PROMPT = (
    "At dawn a small blue sailboat drifts across a calm lake beneath snow-capped peaks. "
    "The camera slowly pans right, soft mist, reflections ripple in golden light, "
    "natural sound of waves and distant birds."
)

VARIED_PROMPTS = (
    "A red fox jumps over a fallen birch log in fresh snow. Low side tracking shot, "
    "snow sprays from its paws, quiet forest and soft crunching sounds.",
    "Close-up of a potter's wet hands shaping a spinning clay bowl. The rim slowly rises. "
    "Warm side light, fixed camera, soft wheel hum and water sounds.",
    "A yellow taxi drives from left to right through rainy city streets at night. "
    "Blue neon reflections ripple in puddles. Low fixed camera, rain and tire noise.",
    "A chef in a white apron flips a pancake in a black skillet and catches it. "
    "Medium shot, sunlit kitchen, gentle sizzling.",
    "Macro shot of a blue butterfly slowly opening its wings on a white flower. "
    "Soft green background, shallow depth of field, light wind and rustling leaves.",
    "A red tram curves around a bend in a snowy town, seen from above. "
    "The camera slowly pulls back. Wheels rumble and a bell rings once.",
    "A golden retriever runs toward the camera through shallow surf. "
    "Fast splashes, wet fur, warm sunset, breaking waves.",
    "A skateboarder wearing a green helmet rides down a concrete ramp and turns. "
    "Smooth lateral tracking shot, bright afternoon light, rattling wheels.",
)
_PROFILE_OFFSETS = {"tela-480p": 2, "tela-720p": 4, "tela-dwd": 6, "tela-pih3": 1, "tela-image": 5}


def comparison_inputs(report: dict[str, Any], runs: int) -> list[dict[str, Any]]:
    """每个测试组共享逐轮输入，避免把换种子和换提示词的效果混在一起。"""
    custom = report.get("prompts")
    if report.get("prompt_mode") == "cache":
        prompt = custom[0] if custom else PROMPT
        return [{"prompt": prompt, "seed": 1729 + i} for i in range(runs)]
    if report["profile"] == "custom" and not custom:
        import random

        custom = random.sample(VARIED_PROMPTS, runs)
    offset = _PROFILE_OFFSETS.get(report["profile"], 0)
    return [
        {
            "prompt": custom[i] if custom else VARIED_PROMPTS[(offset + i) % len(VARIED_PROMPTS)],
            "seed": 1729,
        }
        for i in range(runs)
    ]


def _inspect(
    data: bytes,
    width: int,
    height: int,
    fps: int,
    *,
    expected_frames: int | None = None,
    expect_audio: bool = True,
) -> dict[str, Any]:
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
    expected = expected_frames if expected_frames is not None else align_h3_num_frames(5)
    if frames != expected:
        raise ValueError(f"解码帧数异常，预期 {expected}，实得 {frames}")
    if expect_audio and (
        rate != 32000 or channels != 2 or not samples or abs(samples / rate - frames / fps) > 0.25
    ):
        raise ValueError(f"音频流异常 {samples} 采样 / {rate} Hz / {channels} 声道")
    return {
        "width": width,
        "height": height,
        "frames": frames,
        "fps": fps,
        "audio_samples": samples,
        "audio_rate": rate,
        "audio_channels": channels,
    }


def _check_idle(status: dict[str, Any]) -> None:
    queue = status.get("queue", {})
    if queue.get("running_feature") or queue.get("total_queued"):
        raise RuntimeError("服务正在执行其他任务，请等待队列空闲。")


def new_report(profile: str) -> dict[str, Any]:
    try:
        pkg_ver = version("h3-combo")
    except PackageNotFoundError:
        pkg_ver = "dev"
    return {
        "schema_version": 2,
        "package_version": pkg_ver,
        "profile": profile,
        "started_at": datetime.now(UTC).isoformat(),
        "passed": False,
        "groups": [],
    }
