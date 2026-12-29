"""Colab 单实例监管器。所有状态切换由同一个 asyncio 事件循环串行发起。"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import psutil

from h3_combo.deployment import Action, Deployment, Phase, git, remote_main

logger = logging.getLogger(__name__)
UV_RUN = ["uv", "run", "--locked", "--extra", "colab"]


def kill_group(proc: subprocess.Popen[bytes]) -> None:
    if sys.platform == "win32":
        proc.kill()
    else:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)


def _alive(process: psutil.Process) -> bool:
    try:
        return bool(process.is_running() and process.status() != psutil.STATUS_ZOMBIE)
    except psutil.NoSuchProcess:
        return False


def _validate_checkout(path: Path, target: str) -> None:
    if git(path, "rev-parse", "HEAD") != target or git(path, "status", "--porcelain"):
        raise RuntimeError("目标目录存在本地改动或版本不符")


class Supervisor:
    def __init__(self, root: Path, directory: Path, client: httpx.AsyncClient) -> None:
        self.root = root
        self.directory = directory
        self.socket = directory / "worker.sock"
        self.client = client
        self.current = root
        self.previous: Path | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self.task: asyncio.Task[None] | None = None
        self.inflight = 0
        self.origin = git(root, "remote", "get-url", "origin")
        self.state = Deployment(phase="starting", commit=git(root, "rev-parse", "HEAD"))

    def publish(self, phase: Phase, **changes: Any) -> None:
        self.state = Deployment.model_validate(
            {**self.state.model_dump(), **changes, "phase": phase, "updated_at": datetime.now(UTC)}
        )
        logger.info("部署 %s %s %s", self.state.operation_id, phase, self.state.commit[:10])

    def request(self, action: Action, expected: str | None = None) -> Deployment:
        if self.state.busy:
            if (
                self.state.phase != "unavailable"
                and self.state.action == action
                and (expected is None or self.state.target_commit == expected)
            ):
                return self.state
            if action != "stop":
                raise ValueError("已有操作进行中，请稍后重试。")
        if action == "rollback" and self.previous is None:
            raise ValueError("当前会话没有可回滚版本。")
        if action == "rollback":
            expected = self.state.previous_commit
        elif action in ("restart", "stop"):
            expected = self.state.commit
        if self.task and not self.task.done():
            self.task.cancel()
        self.publish(
            "switching" if action == "stop" else "waiting",
            action=action,
            target_commit=expected,
            operation_id=uuid4().hex,
            error=None,
        )
        self.task = asyncio.create_task(self.apply(action, expected))
        return self.state

    async def launch(self, path: Path, commit: str, *, cold: bool = False) -> None:
        self.socket.unlink(missing_ok=True)
        env = {**os.environ, "H3_SERVICE_SOCKET": str(self.socket)}
        if cold:
            env["H3_PRELOAD_FEATURES"] = ""
        self.process = subprocess.Popen(
            [*UV_RUN, "h3-combo"],
            cwd=path,
            env=env,
            start_new_session=True,
        )
        async with asyncio.timeout(90):
            while self.process.poll() is None:
                await asyncio.sleep(0.5)
                try:
                    version = (
                        await self.client.get("/system/version", timeout=5)
                    ).raise_for_status()
                    if version.json()["commit"] != commit:
                        raise RuntimeError("运行提交号与预期不一致")
                    status = (await self.client.get("/system/status", timeout=5)).raise_for_status()
                    if "hardware" not in status.json():
                        raise RuntimeError("健康检查响应无效")
                except httpx.TransportError:
                    continue
                link = self.directory / "active.tmp"
                link.unlink(missing_ok=True)
                link.symlink_to(path, target_is_directory=True)
                link.replace(self.directory / "active")
                return
        raise RuntimeError("推理服务提前退出")

    async def stop(self, *, force: bool) -> None:
        proc = self.process
        if proc is None:
            return
        if not force and sys.platform != "win32" and proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            for _ in range(50):
                if proc.poll() is not None:
                    break
                await asyncio.sleep(0.1)
        # 独立测试会另建进程组。按本次私有套接字标记查找，包括主进程已退出的孤儿。
        workers = []
        for process in psutil.process_iter():
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                env = process.environ()
                if env.get("H3_SERVICE_SOCKET") == str(self.socket) or (
                    force and env.get("H3_BENCHMARK_CONTROL") == str(self.directory)
                ):
                    workers.append(process)
                    process.kill()
        kill_group(proc)
        for _ in range(50):
            if not any(_alive(p) for p in workers):
                self.process = None
                return
            await asyncio.sleep(0.1)
        raise RuntimeError("仍有推理进程未退出，停止启动新实例")

    async def command(self, path: Path, args: list[str], timeout: float) -> None:
        proc = subprocess.Popen(
            args, cwd=path, start_new_session=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        )
        try:
            async with asyncio.timeout(timeout):
                while proc.poll() is None:
                    await asyncio.sleep(0.25)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, args)
        finally:
            if proc.poll() is None:
                kill_group(proc)

    async def update_target(self, expected: str | None) -> str:
        target = await asyncio.to_thread(remote_main, self.root)
        if expected and expected != target:
            raise RuntimeError("main 不再是期望提交")
        return target

    def rollback_target(self) -> tuple[Path, str]:
        if not self.previous or not self.state.previous_commit:
            raise RuntimeError("没有可回滚的版本")
        return self.previous, self.state.previous_commit

    async def prepare(self, path: Path, target: str) -> None:
        await self.command(
            self.root,
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "--branch",
                "main",
                "--",
                self.origin,
                str(path),
            ],
            180,
        )
        if git(path, "rev-parse", "HEAD") != target:
            raise RuntimeError("拉取期间 main 已变更，请重新检查版本")
        await self.command(path, ["uv", "sync", "--locked", "--extra", "colab"], 1200)
        await self.command(path, [*UV_RUN, "python", "-m", "h3_combo.colab"], 300)

    def discard(self, path: Path | None) -> None:
        if path is None or path in (self.root, self.current, self.previous):
            return
        if path.parent == self.directory and path.name.startswith("release-"):
            try:
                shutil.rmtree(path)
            except OSError:
                logger.exception("清理已淘汰的服务环境失败")

    async def drain(self) -> None:
        while True:
            if not self.inflight:
                response = await self.client.get("/system/version", timeout=10)
                if response.raise_for_status().json()["busy"] is False:
                    return
            await asyncio.sleep(1)

    async def apply(self, action: Action, expected: str | None) -> None:
        old = self.current
        original = self.state.commit
        target = original
        candidate = old
        try:
            if action != "stop":
                await self.drain()
            if action == "update":
                self.publish("preparing")
                target = await self.update_target(expected)
                if target == original:
                    self.publish("succeeded", target_commit=target)
                    return
                self.publish("preparing", target_commit=target)
                candidate = Path(tempfile.mkdtemp(prefix="release-", dir=self.directory))
                await self.prepare(candidate, target)
            elif action == "rollback":
                candidate, target = self.rollback_target()
            if action != "stop":
                await asyncio.to_thread(_validate_checkout, candidate, target)
                await self.drain()
            self.publish("switching")
            await self.stop(force=action == "stop")
            await self.launch(candidate, target, cold=action == "stop")
            if candidate != old:
                obsolete = self.previous
                self.current, self.previous = candidate, old
                self.publish("succeeded", commit=target, previous_commit=original)
                await asyncio.to_thread(self.discard, obsolete)
            else:
                self.publish("succeeded")
        except Exception as exc:
            logger.exception("服务操作失败")
            message = f"{self.state.phase} 失败 ({type(exc).__name__})，请查看服务日志"
            if self.state.phase != "switching":
                self.publish("failed", error=message)
                return
            self.publish("recovering", error=message)
            try:
                await self.stop(force=True)
                await self.launch(old, original, cold=True)
            except Exception:
                logger.exception("恢复失败")
                self.publish("unavailable", error="恢复失败，请重试紧急重启或重新运行 Cell 2、3")
            else:
                self.publish("rolled_back")
        finally:
            if candidate != old and candidate != self.current:
                await asyncio.to_thread(self.discard, candidate)
