"""检查 Colab 当前源码、零 PyTorch uv 环境与 Tela CUDA 支持。"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tomllib
from importlib.metadata import distribution, version
from pathlib import Path

from h3_combo.benchmark import PROFILE_NAMES


def _check_dependencies() -> None:
    from packaging.requirements import Requirement

    stack = [("h3-combo", "colab")]
    checked: set[tuple[str, str]] = set()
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
    for package in ("h3-combo", "huggingface-hub", "av", "numpy", "pillow"):
        print(f"{package} {version(package)}", flush=True)

    if shutil.which("nvidia-smi"):
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        name, cap, mem_mib, driver = (p.strip() for p in out.splitlines()[0].split(",")[:4])
        cc_num = round(float(cap) * 10)
        print(
            f"{name} · SM{cc_num} · {float(mem_mib) / 1024:.1f} GiB · 驱动 {driver}",
            flush=True,
        )
        if cc_num not in (86, 89, 120, 121):
            raise RuntimeError(
                f"Tela 预编译内核仅支持 SM86/89/120/121，当前设备 SM{cc_num} 不受支持。"
            )
    else:
        print("未检测到 nvidia-smi，将以 Mock 模式启动（无法执行真实 Tela CUDA 推理）。")
    print("纯 Tela 零 PyTorch 环境检查通过，尚未加载模型。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", action="store_true", help="输出可用测试方案")
    if parser.parse_args().profiles:
        print(json.dumps(list(PROFILE_NAMES)))
    else:
        check_runtime()
