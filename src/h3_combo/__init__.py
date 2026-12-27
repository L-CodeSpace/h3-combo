from __future__ import annotations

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
