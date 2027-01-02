from __future__ import annotations

import os
from typing import Any

# 默认禁用易卡死的 hf-xet 协议，改用稳定可续传的 HTTP / hf-transfer 通道。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

APP_VERSION = "0.18.10"


def create_app(*args: Any, **kwargs: Any) -> Any:
    """延迟导入 FastAPI 应用工厂，避免子进程导入 h3_combo.* 时拉起完整服务端依赖环。"""
    from h3_combo.server.app import create_app as _create_app

    return _create_app(*args, **kwargs)


def main() -> None:
    """命令行入口：启动 H3-Combo FastAPI 服务与纯 Tela 控制台。"""
    import uvicorn

    from h3_combo.config import AppSettings

    settings = AppSettings()
    uvicorn.run(
        create_app(settings),
        uds=os.environ.get("H3_SERVICE_SOCKET") or None,
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


__all__ = ["APP_VERSION", "create_app", "main"]
