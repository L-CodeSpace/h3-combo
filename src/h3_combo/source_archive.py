"""Colab 源码包协议。Notebook 和监管进程在 uv 同步之前也能用标准库运行。"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

MARKER = ".h3-source.json"
WEB_BUNDLE_RELPATH = "src/h3_combo/web/index.html"
WEB_BUNDLE_TAG = "web-bundle"
REQUIRED = {
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "colab/runtime.py",
    "src/h3_combo/source_archive.py",
    "src/h3_combo/colab_gateway.py",
    "src/h3_combo/server/routers/system.py",
}
MAX_ARCHIVE = 32 * 1024 * 1024
MAX_UNPACKED = 128 * 1024 * 1024
MAX_WEB_BUNDLE = 16 * 1024 * 1024


def repository(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*", value):
        raise ValueError("GitHub 仓库应为 owner/repo")
    return value


def revision(value: str) -> str:
    if not re.fullmatch("[a-f0-9]{40}", value):
        raise ValueError("源码包缺少有效的 GitHub 提交号")
    return value


def remote_main(repo: str) -> str:
    # GitHub 的全局 PAX 头位于包首。只读取头部即可查询 main，避免匿名 API 配额。
    url = (
        f"https://codeload.github.com/{repository(repo)}/tar.gz/refs/heads/main?t={time.time_ns()}"
    )
    with (
        urllib.request.urlopen(url, timeout=30) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        return revision(archive.pax_headers.get("comment", ""))


def _fingerprint(root: Path) -> str:
    digest = hashlib.sha256()

    # 只忽略运行时生成的目录。也检查新增的源码，防止重启时加载未记录的模块。
    def visit(directory: Path) -> None:
        for file in sorted(directory.iterdir()):
            if directory == root and file.name in {
                MARKER,
                ".venv",
                "cache",
                "outputs",
                "uploads",
                ".pytest_cache",
                ".ruff_cache",
                ".mypy_cache",
            }:
                continue
            if file.is_symlink():
                raise ValueError("源码目录出现符号链接")
            if file.is_dir():
                if file.name != "__pycache__":
                    visit(file)
            elif file.is_file():
                digest.update(file.relative_to(root).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(file.read_bytes()).digest())
            else:
                raise ValueError("源码目录出现特殊文件")

    visit(root)
    return digest.hexdigest()


def metadata(root: Path) -> tuple[str, str, str]:
    data = json.loads((root / MARKER).read_text(encoding="utf-8"))
    return repository(data["repo"]), revision(data["commit"]), data["fingerprint"]


def validate(root: Path, repo: str, commit: str) -> None:
    if metadata(root) != (repo, commit, _fingerprint(root)):
        raise RuntimeError("源码目录存在本地改动或版本不符")


def ensure_web_bundle(dest: Path, repo: str) -> Path:
    """确保解压目录内存在单文件前端产物；源码包不含构建产物时从 GitHub Release 自动拉取。"""
    target = dest / WEB_BUNDLE_RELPATH
    if target.is_file() and target.stat().st_size > 0:
        return target

    repo = repository(repo)
    override = os.environ.get("H3_WEB_BUNDLE_URL", "").strip()
    if override:
        candidates = [override]
    else:
        stamp = time.time_ns()
        candidates = [
            f"https://github.com/{repo}/releases/download/{WEB_BUNDLE_TAG}/index.html?t={stamp}",
            f"https://github.com/{repo}/releases/latest/download/index.html?t={stamp}",
        ]

    last_error: Exception | None = None
    for url in candidates:
        req = urllib.request.Request(url, headers={"User-Agent": "H3-Combo-Deploy"})
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                data = response.read(MAX_WEB_BUNDLE + 1)
        except (urllib.error.URLError, OSError) as exc:
            last_error = exc
            continue
        if len(data) > MAX_WEB_BUNDLE:
            raise ValueError("前端单文件产物超过大小限制")
        head = data[:512].lstrip().lower()
        if len(data) < 64 or (b"<!doctype html" not in head and b"<html" not in head):
            last_error = ValueError(f"前端产物内容无效: {url}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".html.tmp")
        tmp.write_bytes(data)
        tmp.replace(target)
        return target

    raise RuntimeError(
        f"无法获取前端单文件产物 {WEB_BUNDLE_RELPATH}"
        f"（请确认 GitHub Release `{WEB_BUNDLE_TAG}` 已发布）"
    ) from last_error


def unpack(archive: tarfile.TarFile, dest: Path, repo: str, expected: str | None = None) -> str:
    """仅写入本次创建的空版本目录，不采纳压缩包提供的链接、权限或元数据。"""
    repo = repository(repo)
    commit = revision(archive.pax_headers.get("comment", ""))
    if expected is not None and commit != expected:
        raise ValueError("下载的源码与目标提交不一致")
    if dest.is_symlink() or any(dest.iterdir()):
        raise ValueError("源码解压目录必须为空")
    prefix = repo.split("/")[1] + "-" + (expected or "main")
    files: set[str] = set()
    total = 0
    for index, member in enumerate(archive):
        total += member.size
        if index >= 10000 or total > MAX_UNPACKED:
            raise ValueError("源码包超过解压限制")
        parts = member.name.split("/")
        if (
            parts[0] != prefix
            or "\\" in member.name
            or ":" in member.name
            or any(p in {"", ".", "..", ".git", ".venv", MARKER} for p in parts)
            or not (member.isdir() or member.isreg())
            or member.issparse()
        ):
            raise ValueError("源码包有异常路径或非普通文件")
        if member.isdir():
            continue
        if len(parts) < 2:
            raise ValueError("源码包根目录无效")
        relative = "/".join(parts[1:])
        path = dest / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        content = archive.extractfile(member)
        if content is None:
            raise ValueError("无法读取源码文件")
        with content, path.open("xb") as out:
            out.write(content.read())
        if member.size:
            files.add(relative)
    if missing := REQUIRED - files:
        raise ValueError(f"源码包缺少必要文件 {sorted(missing)}")
    ensure_web_bundle(dest, repo)
    info = {"repo": repo, "commit": commit, "fingerprint": _fingerprint(dest)}
    (dest / MARKER).write_text(json.dumps(info), encoding="utf-8")
    return commit


def download(dest: Path, repo: str, target: str) -> None:
    url = f"https://codeload.github.com/{repository(repo)}/tar.gz/{revision(target)}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(MAX_ARCHIVE + 1)
    if len(data) > MAX_ARCHIVE:
        raise ValueError("源码压缩包过大")
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        raw = stream.read(MAX_UNPACKED + 1)
    if len(raw) > MAX_UNPACKED:
        raise ValueError("源码包超过解压限制")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        unpack(archive, dest, repo, target)


if __name__ == "__main__":
    download(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
