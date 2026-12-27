#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] 检查并安装 uv 与 aria2c 多线程下载器 ==="
if ! command -v aria2c >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq aria2 || true
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

REPO_DIR="${1:-$(pwd)}"
echo "=== [2/4] 使用 uv 零编译极速安装 h3-combo 与预编译 Hub 加速核 ==="
# 保留 Colab 镜像预装的 CUDA PyTorch（不使用 --upgrade 覆盖 torch），
# 通过轻量级 kernels 包直接加载预编译 Hugging Face Hub 注意力内核
# （sage_hub / sage_blackwell_hub / flash_4_hub / _flash_3_hub / flash_hub），
# 避免在 Colab 上耗时从 CUDA 源码编译 sageattention / flash-attn。
uv pip install --system -e "${REPO_DIR}[cuda,accel]"

echo "=== [3/4] 检查 Diffusers（MiniMax-H3 / Qwen-Image 2.1 / FLUX.3）与 Flash 扩展 ==="
if ! python3 -c "import diffusers.modular_pipelines.minimax_h3; from diffusers import QwenImage21Pipeline" >/dev/null 2>&1; then
  echo "[提示] 当前 diffusers 尚未内置 minimax_h3 或 QwenImage21Pipeline，正在拉取最新 diffusers..."
  uv pip install --system --upgrade "diffusers @ git+https://github.com/huggingface/diffusers.git"
fi

uv pip install --system --no-deps "hyperflow-h3-flash @ git+https://github.com/Video-Rebirth/hyperflow-h3-flash" \
  || echo "[提示] 可选包装器 hyperflow-h3-flash 跳过安装，已保留 Diffusers AutoModel 原生加载路径"

echo "=== [4/4] 校验 CUDA 与预编译加速组件栈 ==="
python3 - <<'PY'
import importlib.util
import torch

print("PyTorch:", torch.__version__, "| CUDA 可用:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | SM{props.major}{props.minor} | 显存: {props.total_memory / (1024**3):.1f} GB")
for pkg in ("diffusers", "transformers", "bitsandbytes", "kernels", "mmgp", "torchao", "av", "httpx", "einops", "soundfile"):
    print(f"  - {pkg}: {'已安装' if importlib.util.find_spec(pkg) else '未安装'}")
PY
echo "=== 极速安装完成（零 CUDA 源码编译） ==="
