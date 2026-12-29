"""Colab 监管进程和单个服务实例之间的本机更新协议。"""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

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


def remote_main(root: Path) -> str:
    result = git(root, "ls-remote", "--exit-code", "origin", "refs/heads/main")
    return result.split()[0]
