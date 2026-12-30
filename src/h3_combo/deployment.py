"""Colab 监管进程和单个服务实例之间的本机更新协议。"""

from __future__ import annotations

import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from h3_combo.source_archive import MARKER, metadata, repository, revision, validate

Action = Literal["stop", "update", "restart", "rollback"]
Commit = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
Phase = Literal[
    "starting",
    "ready",
    "waiting",
    "preparing",
    "switching",
    "recovering",
    "succeeded",
    "failed",
    "rolled_back",
    "unavailable",
]


class Deployment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    phase: Phase
    commit: Commit
    previous_commit: Commit | None = None
    operation_id: str | None = None
    action: Action | None = None
    target_commit: Commit | None = None
    error: str | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def busy(self) -> bool:
        return self.phase not in {"ready", "succeeded", "failed", "rolled_back"}


def git(root: Path, *args: str, timeout: int = 30) -> str:
    return subprocess.check_output(
        ["git", *args],
        cwd=root,
        text=True,
        timeout=timeout,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    ).strip()


def current_commit(root: Path) -> str:
    if (root / MARKER).is_file():
        return metadata(root)[1]
    # 已经在运行的旧监管进程首次升级时仍会交给新 Worker 一个浅克隆。
    return revision(git(root, "rev-parse", "HEAD"))


def checkout_source(root: Path) -> tuple[str, str]:
    if (root / MARKER).is_file():
        repo, commit, _ = metadata(root)
        validate(root, repo, commit)
        return repo, commit
    # 兼容本地开发和旧版 Notebook 的 Git 工作区。压缩包启动不走此分支。
    origin = git(root, "remote", "get-url", "origin")
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:)(.+)", origin)
    if match is None:
        raise ValueError("监管服务只接受 GitHub 仓库来源")
    return repository(match[1].removesuffix(".git")), current_commit(root)
