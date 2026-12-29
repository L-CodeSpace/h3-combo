from __future__ import annotations

import os

# 默认禁用易在 `Reconstructing (incomplete total...)` 处卡死的 hf-xet 协议，
# 改用稳定可续传的标准 HTTP / hf_transfer 通道（允许用户显式设 HF_HUB_DISABLE_XET=0 覆盖）。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# 必须在 import transformers / torch 之前设置：
# 1) 关闭 transformers v5 core_model_loading 多线程并发物化，避免加载期瞬时显存/内存尖峰；
# 2) 开启 PyTorch 可扩展显存段减少碎片。
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# 必须在 import diffusers 之前设置：diffusers/models/attention_dispatch.py 在模块导入期
# 一次性捕获 DIFFUSERS_TRUST_REMOTE_KERNELS，用于放行预编译 SageAttention Hub 内核。
os.environ.setdefault("DIFFUSERS_TRUST_REMOTE_KERNELS", "true")

import uvicorn

from h3_combo.config import AppSettings
from h3_combo.server.app import create_app


def main() -> None:
    """命令行入口：启动 H3-Combo FastAPI OpenAPI 服务与操作台。"""
    settings = AppSettings()
    uvicorn.run(
        create_app(settings),
        uds=os.environ.get("H3_SERVICE_SOCKET"),
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


__all__ = ["create_app", "main"]
