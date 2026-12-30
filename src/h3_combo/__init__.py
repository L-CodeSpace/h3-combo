from __future__ import annotations

import os

# 默认禁用易卡死的 hf-xet 协议，改用稳定可续传的 HTTP / hf-transfer 通道。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import uvicorn

from h3_combo.config import AppSettings
from h3_combo.server.app import create_app


def main() -> None:
    """命令行入口：启动 H3-Combo FastAPI 服务与纯 Tela 控制台。"""
    settings = AppSettings()
    uvicorn.run(
        create_app(settings),
        uds=os.environ.get("H3_SERVICE_SOCKET") or None,
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


__all__ = ["create_app", "main"]
