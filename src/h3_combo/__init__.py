from __future__ import annotations

import os

# 默认禁用易在 `Reconstructing (incomplete total...)` 处卡死的 hf-xet 协议，
# 改用稳定可续传的标准 HTTP / hf_transfer 通道（允许用户显式设 HF_HUB_DISABLE_XET=0 覆盖）。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import uvicorn

from h3_combo.config import AppSettings
from h3_combo.server.app import create_app


def main() -> None:
    """命令行入口：启动 H3-Combo FastAPI OpenAPI 服务与操作台。"""
    settings = AppSettings()
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


__all__ = ["create_app", "main"]
