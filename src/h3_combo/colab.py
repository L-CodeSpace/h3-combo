"""检查 Colab 当前源码、uv 环境与推理接口，或输出可用的实测方案。"""

from __future__ import annotations

import argparse
import importlib
import json
import tomllib
from importlib.metadata import distribution, version
from pathlib import Path

from h3_combo.benchmark import PROFILES


def _check_dependencies() -> None:
    from packaging.requirements import Requirement

    # 递归检查项目声明的组合 extra，避免在安装脚本中重复维护版本约束。
    stack = [("h3-combo", "colab"), ("hyperflow-h3-flash", "")]
    checked = set()
    while stack:
        name, extra = stack.pop()
        if (name, extra) in checked:
            continue
        checked.add((name, extra))
        for text in distribution(name).requires or []:
            req = Requirement(text)
            if req.marker and not req.marker.evaluate({"extra": extra}):
                continue
            installed = version(req.name)
            if not req.specifier.contains(installed, prereleases=True):
                raise RuntimeError(f"{name} 需要 {req}，当前为 {installed}")
            if req.name == "h3-combo":
                stack.extend((req.name, group) for group in req.extras)


def check_runtime() -> None:
    root = Path.cwd()
    if Path(__file__).resolve() != (root / "src/h3_combo/colab.py").resolve():
        raise RuntimeError("导入的 h3_combo 与当前项目源码不一致，请在项目根目录同步 uv 环境。")
    with (root / "pyproject.toml").open("rb") as file:
        expected = tomllib.load(file)["project"]["version"]
    if version("h3-combo") != expected:
        raise RuntimeError(f"项目安装信息与源码版本 {expected} 不一致，请重新同步 uv 环境。")
    if not (root / "src/h3_combo/web/index.html").is_file():
        raise RuntimeError("项目缺少已构建的前端，请检查 main 分支。")
    _check_dependencies()
    for package in (
        "h3-combo",
        "diffusers",
        "peft",
        "hyperflow-h3-flash",
        "torch",
        "torchao",
        "transformers",
        "kernels",
        "av",
    ):
        print(f"{package} {version(package)}", flush=True)

    torch = importlib.import_module("torch")
    diffusers = importlib.import_module("diffusers")
    hyperflow = importlib.import_module("hyperflow_h3_flash")
    if not hasattr(diffusers.MiniMaxH3ModularPipeline, "load_lora_weights") or not callable(
        diffusers.QwenImage21Pipeline
    ):
        raise RuntimeError("未找到 H3 LoRA 或 Qwen Image 2.1 接口")
    modular = importlib.import_module("diffusers.modular_pipelines.modular_pipeline")
    state = modular.PipelineState()
    state.set("height", 480)
    if state.get("height") != 480:
        raise RuntimeError("Diffusers PipelineState 不兼容")
    for workflow in ("t2va", "fl2va", "ref2va"):
        encoder = hyperflow.flash_blocks(workflow).sub_blocks["text_encoder"]
        outputs = {item.name for item in encoder.intermediate_outputs}
        if not {"prompt_embeds", "text_token_tags"} <= outputs:
            raise RuntimeError(f"HyperFlow {workflow} 文本编码器输出不兼容 {outputs}")
    for steps in (4, 8):
        scheduler = diffusers.MiniMaxH3Scheduler()
        scheduler.set_timesteps(steps + 1)
        if len(scheduler.timesteps) != steps:
            raise RuntimeError(f"H3 调度器无法配置 {steps} 次去噪")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"{props.name} · SM{props.major}{props.minor} · {props.total_memory / 2**30:.1f} GiB")
    else:
        print("CUDA 不可用，无法执行真实推理测试。")
    print("依赖版本和推理接口检查通过，尚未加载模型。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", action="store_true", help="输出可用测试方案")
    if parser.parse_args().profiles:
        print(json.dumps(list(PROFILES)))
    else:
        check_runtime()
