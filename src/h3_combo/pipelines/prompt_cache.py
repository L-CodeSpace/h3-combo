from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _CacheEntry:
    tensors: dict[str, Any]
    size_bytes: int


def _estimate_tensor_tree_bytes(obj: Any) -> int:
    """递归估算张量或容器占用的字节数，用于有界 LRU 内存预算控制。"""
    if obj is None:
        return 0
    if hasattr(obj, "numel") and hasattr(obj, "element_size"):
        try:
            return int(obj.numel()) * int(obj.element_size())
        except Exception:
            return 0
    if isinstance(obj, dict):
        return sum(_estimate_tensor_tree_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_tensor_tree_bytes(v) for v in obj)
    return 0


def _clone_to_cpu_detached(obj: Any) -> Any:
    """将张量树安全拷贝并 detach 到 CPU RAM，避免引用残留导致显存泄露或被原地改写。"""
    if obj is None:
        return None
    if hasattr(obj, "detach") and hasattr(obj, "to"):
        t = obj.detach()
        if str(getattr(t, "device", "cpu")) != "cpu":
            t = t.to("cpu")
        return t.clone()
    if isinstance(obj, dict):
        return {k: _clone_to_cpu_detached(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu_detached(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu_detached(v) for v in obj)
    return obj


def _restore_to_device(obj: Any, device: Any | None = None) -> Any:
    """将缓存的 CPU 张量树浅拷贝/搬运到目标设备（若 device 为 None 则返回 CPU 克隆）。"""
    if obj is None:
        return None
    if hasattr(obj, "detach") and hasattr(obj, "to"):
        t = obj.detach()
        if device is not None:
            return t.to(device=device)
        return t.clone()
    if isinstance(obj, dict):
        return {k: _restore_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_restore_to_device(v, device) for v in obj)
    return obj


_FULL_HASH_LIMIT_BYTES = 16 * 1024 * 1024
_PARTIAL_HASH_CHUNK_BYTES = 1024 * 1024


def fingerprint_media_paths(items: Sequence[tuple[str, Path]]) -> str:
    """为参考图、首尾帧、遮罩与参考音视频计算稳定的内容 SHA-256 指纹（借鉴 ComfyUI 节点缓存）。

    - 文件体积 <= 16 MB（图像/短音频）直接全量哈希，确保像素改动 100% 失效缓存；
    - 文件体积 > 16 MB（视频/长音频）按「字节大小 + 头 1 MB + 尾 1 MB」毫秒级哈希。
    """
    if not items:
        return ""
    h = hashlib.sha256()
    for field_name, path in items:
        h.update(field_name.encode("utf-8"))
        h.update(b"=")
        try:
            st = path.stat()
            size = int(st.st_size)
            h.update(f"{size}:".encode())
            with path.open("rb") as fh:
                if size <= _FULL_HASH_LIMIT_BYTES:
                    while True:
                        chunk = fh.read(_PARTIAL_HASH_CHUNK_BYTES)
                        if not chunk:
                            break
                        h.update(chunk)
                else:
                    h.update(fh.read(_PARTIAL_HASH_CHUNK_BYTES))
                    fh.seek(max(0, size - _PARTIAL_HASH_CHUNK_BYTES))
                    h.update(fh.read(_PARTIAL_HASH_CHUNK_BYTES))
        except OSError:
            h.update(str(path).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class PromptEmbeddingCache:
    """跨请求提示词 Embedding 有界 LRU 缓存（借鉴 SGLang Diffusion）。

    核心收益：
    - 抽卡换种子 / 批量生成 / 长视频第 2..N 段续写时，直接命中 CPU 缓存的
      `prompt_embeds` / `negative_prompt_embeds`（或 H3 阶段 1 编码中间态），
      100% 跳过 11.4 GB UMT5-XXL 与 32B Qwen3-VL 文本编码阶段（省下数秒到两分钟）。
    - 严格受 `max_entries` 与 `max_bytes` 双重上限约束，绝不撑爆 53 GB Colab 内存。
    """

    def __init__(
        self,
        *,
        max_entries: int = 32,
        max_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._total_bytes = 0
        self._hits = 0
        self._misses = 0

    @staticmethod
    def make_key(
        namespace: str,
        *,
        prompt: str,
        negative_prompt: str = "",
        extra: dict[str, Any] | None = None,
    ) -> str:
        """基于命名空间、正负提示词及关键条件参数生成稳定 SHA-256 缓存键。"""
        h = hashlib.sha256()
        h.update(namespace.encode("utf-8"))
        h.update(b"\x00")
        h.update(prompt.encode("utf-8"))
        h.update(b"\x00")
        h.update(negative_prompt.encode("utf-8"))
        if extra:
            for k in sorted(extra.keys()):
                h.update(b"\x00")
                h.update(str(k).encode("utf-8"))
                h.update(b"=")
                h.update(str(extra[k]).encode("utf-8"))
        return h.hexdigest()

    def get(self, key: str, *, device: Any | None = None) -> dict[str, Any] | None:
        """按 key 读取并刷新 LRU 热度；返回张量的目标设备副本（未命中返回 None）。"""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            restored = _restore_to_device(entry.tensors, device=device)
            return restored if isinstance(restored, dict) else None

    def put(self, key: str, tensors: dict[str, Any]) -> bool:
        """将张量字典 detach 到 CPU 后写入缓存，超出条目或字节预算时淘汰最旧记录。"""
        if not tensors:
            return False
        cpu_copy = _clone_to_cpu_detached(tensors)
        if not isinstance(cpu_copy, dict):
            return False
        size_bytes = _estimate_tensor_tree_bytes(cpu_copy)
        if size_bytes > self.max_bytes:
            logger.debug(
                "PromptEmbeddingCache 跳过超大条目（%.1f MB > 上限 %.1f MB）",
                size_bytes / (1024**2),
                self.max_bytes / (1024**2),
            )
            return False

        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._total_bytes = max(0, self._total_bytes - old.size_bytes)

            while self._entries and (
                len(self._entries) >= self.max_entries
                or self._total_bytes + size_bytes > self.max_bytes
            ):
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - evicted.size_bytes)

            self._entries[key] = _CacheEntry(tensors=cpu_copy, size_bytes=size_bytes)
            self._total_bytes += size_bytes
            return True

    def clear(self) -> None:
        """清空全部缓存并释放 CPU 内存引用。"""
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0

    def stats(self) -> dict[str, int]:
        """返回当前缓存条数、字节占用与命中统计。"""
        with self._lock:
            return {
                "entries": len(self._entries),
                "total_bytes": self._total_bytes,
                "hits": self._hits,
                "misses": self._misses,
            }
