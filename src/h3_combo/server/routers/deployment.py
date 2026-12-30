"""管理操作由独立的 Colab 入口进程执行，推理服务提供相同的 OpenAPI 定义。"""

from __future__ import annotations

import asyncio
import tarfile
from http.client import HTTPException as HTTPProtocolError
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from h3_combo.deployment import Action, Commit, Deployment
from h3_combo.server.deps import valid_admin_secret
from h3_combo.source_archive import remote_main
from h3_combo.supervisor import Supervisor


class UpdateCheck(BaseModel):
    commit: Commit
    latest: Commit
    available: bool


class UpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_commit: Commit | None = None


async def manager(
    request: Request,
    secret: Annotated[str | None, Header(alias="X-H3-Admin-Secret")] = None,
) -> Supervisor:
    control: Supervisor | None = getattr(request.app.state, "supervisor", None)
    if control is None:
        raise HTTPException(409, "此操作需要通过 Colab 监管进程启动。")
    if not valid_admin_secret(request.app.state.admin_secret, secret):
        raise HTTPException(403, "需要管理员密钥。")
    return control


Control = Annotated[Supervisor, Depends(manager)]
router = APIRouter(prefix="/system", tags=["服务更新"])


@router.get("/update/check", operation_id="checkServiceUpdate", response_model=UpdateCheck)
async def check_update(control: Control) -> UpdateCheck:
    try:
        latest = await asyncio.to_thread(remote_main, control.repo)
    except (OSError, ValueError, EOFError, HTTPProtocolError, tarfile.TarError) as exc:
        raise HTTPException(502, "查询 GitHub main 提交失败，请检查网络和服务日志。") from exc
    current = control.state.commit
    return UpdateCheck(commit=current, latest=latest, available=latest != current)


@router.get("/update/status", operation_id="getUpdateStatus", response_model=Deployment)
async def update_status(control: Control) -> Deployment:
    """当前或最近一次操作，按 operation_id 区分请求。"""
    return control.state


def _request(control: Supervisor, action: Action, expected: str | None = None) -> Deployment:
    try:
        return control.request(action, expected)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/update", operation_id="updateService", response_model=Deployment, status_code=202)
async def update_service(control: Control, body: UpdateRequest | None = None) -> Deployment:
    """等待现有任务完成，更新到固定来源 main，可限定期望的提交号。"""
    return _request(control, "update", body.expected_commit if body else None)


@router.post("/restart", operation_id="restartService", response_model=Deployment, status_code=202)
async def restart_service(control: Control) -> Deployment:
    """等待任务完成后重启当前版本。"""
    return _request(control, "restart")


@router.post(
    "/stop", operation_id="forceRestartService", response_model=Deployment, status_code=202
)
async def force_restart_service(control: Control) -> Deployment:
    """紧急中断任务与更新，强制回收推理进程，重启最后可用版本并跳过预加载。"""
    return _request(control, "stop")


@router.post(
    "/rollback", operation_id="rollbackService", response_model=Deployment, status_code=202
)
async def rollback_service(control: Control) -> Deployment:
    return _request(control, "rollback")
