from __future__ import annotations

import hmac
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from h3_combo.server.state import AppContainer

_VALID_USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def get_container(request: Request) -> AppContainer:
    """依赖注入函数：获取由 lifespan 托管的应用运行时容器。"""
    container: AppContainer = request.app.state.container
    return container


ContainerDep = Annotated[AppContainer, Depends(get_container)]


@contextmanager
def model_admission(container: AppContainer, *, tela: bool = False) -> Iterator[None]:
    """串行化对比测试与 Tela 生成任务的准入检查，不在推理期间持锁。"""
    with container.admission_lock:
        if container.queue.benchmark_active:
            raise HTTPException(status.HTTP_409_CONFLICT, "正在执行对比测试，请稍后再试。")
        if not tela:
            if container.queue.tela_active:
                raise HTTPException(
                    status.HTTP_409_CONFLICT,
                    "Tela 任务正在生成或排队，请等待完成后再执行此操作。",
                )
            container.queue.release_idle_tela()
        yield


@dataclass(frozen=True)
class ClientIdentity:
    """从请求头解析出的客户端用户标识与管理员密钥校验结果。"""

    user_id: str | None
    is_admin: bool
    admin_secret_invalid: bool


def _normalize_user_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or not _VALID_USER_ID_RE.match(cleaned):
        return None
    return cleaned


def valid_admin_secret(secret: str, supplied: str | None) -> bool:
    configured = secret.strip()
    provided = (supplied or "").strip()
    return bool(
        configured
        and provided
        and hmac.compare_digest(provided.encode("utf-8"), configured.encode("utf-8"))
    )


def get_client_identity(
    container: ContainerDep,
    x_h3_user_id: Annotated[str | None, Header(alias="X-H3-User-Id")] = None,
    x_h3_admin_secret: Annotated[str | None, Header(alias="X-H3-Admin-Secret")] = None,
) -> ClientIdentity:
    """解析多用户 ID 与管理员密钥（恒定时间比对，留空配置时永不放行管理员视角）。"""
    user_id = _normalize_user_id(x_h3_user_id)
    admin = valid_admin_secret(container.settings.admin_secret, x_h3_admin_secret)
    return ClientIdentity(
        user_id=user_id,
        is_admin=admin,
        admin_secret_invalid=bool((x_h3_admin_secret or "").strip()) and not admin,
    )


ClientIdentityDep = Annotated[ClientIdentity, Depends(get_client_identity)]


def resolve_assets_or_404(container: AppContainer, asset_ids: tuple[str, ...]) -> list[str]:
    paths: list[str] = []
    for aid in asset_ids:
        try:
            paths.append(str(container.assets.resolve_path(aid)))
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"未找到上传素材 '{aid}'，请先调用 POST /assets/upload 上传。",
            ) from exc
    return paths
