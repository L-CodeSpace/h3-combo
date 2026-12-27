from __future__ import annotations

import contextlib
import logging
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from pydantic import BaseModel, ConfigDict, Field

_LINE_PATTERN = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+\|\s+"
    r"(?P<level>[A-Z]+)\s+\|\s+(?P<logger>[^|]+?)\s+\|\s+(?P<msg>.*)$"
)


class LogEntry(BaseModel):
    """单条结构化日志记录（带 1-indexed 全局行号，供彩色前端高亮与区间翻页）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    line: int = Field(ge=1, description="1-indexed 全局行号。")
    timestamp: str = Field(description="日志时间戳（YYYY-MM-DD HH:MM:SS.mmm）。")
    level: str = Field(description="日志级别（DEBUG/INFO/WARNING/ERROR/CRITICAL）。")
    logger_name: str = Field(description="来源 logger 名称。")
    message: str = Field(description="日志正文。")
    raw: str = Field(description="写入日志文件的原始完整文本行。")


class LogQueryResponse(BaseModel):
    """按起始/结束行号或增量游标查询得到的日志切片响应。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    log_file: str = Field(description="后端落盘日志文件路径。")
    total_lines: int = Field(ge=0, description="当前内存中保存的总日志行数。")
    start_line: int = Field(ge=0, description="本次返回切片的起始行号（空时为 0）。")
    end_line: int = Field(ge=0, description="本次返回切片的结束行号（空时为 0）。")
    has_more_before: bool = Field(description="起始行之前是否还有更早的历史日志可向上滚动加载。")
    has_more_after: bool = Field(description="结束行之后是否还有更新的日志。")
    entries: tuple[LogEntry, ...] = Field(description="有序日志行列表。")


class _StoreLogHandler(logging.Handler):
    def __init__(self, store: InMemoryFileLogStore) -> None:
        super().__init__(level=logging.DEBUG)
        self._store = store

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._store.append_record(record)
        except Exception:
            self.handleError(record)


class InMemoryFileLogStore:
    """线程安全的全量内存 + 实时落盘日志中心。

    - 所有日志行全量保存在内存中（支持按起止行号毫秒级查询与向上滚动翻页）；
    - 同步实时追加写入磁盘日志文件并 flush，方便 Colab 侧随时排查或下载。
    """

    def __init__(self, log_file: Path) -> None:
        self._log_file = log_file
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._entries: list[LogEntry] = []
        self._fh: TextIO | None = None
        self._handler: _StoreLogHandler | None = None
        self._attached_loggers: list[logging.Logger] = []

        self._load_existing_file()
        self._fh = self._log_file.open("a", encoding="utf-8")

    @property
    def log_file(self) -> Path:
        return self._log_file

    def _load_existing_file(self) -> None:
        if not self._log_file.is_file():
            return
        try:
            lines = self._log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        for raw_line in lines:
            if not raw_line:
                continue
            self._entries.append(self._parse_raw_line(len(self._entries) + 1, raw_line))

    @staticmethod
    def _parse_raw_line(line_no: int, raw: str) -> LogEntry:
        match = _LINE_PATTERN.match(raw)
        if match:
            return LogEntry(
                line=line_no,
                timestamp=match.group("ts").strip(),
                level=match.group("level").strip().upper(),
                logger_name=match.group("logger").strip(),
                message=match.group("msg"),
                raw=raw,
            )
        return LogEntry(
            line=line_no,
            timestamp="",
            level="INFO",
            logger_name="system",
            message=raw,
            raw=raw,
        )

    def attach_to_logging(self) -> None:
        """挂载到 Python root logger 及常用组件 logger，确保全链路日志统一落盘入内存。"""
        with self._lock:
            if self._handler is not None:
                return
            handler = _StoreLogHandler(self)
            self._handler = handler

            root = logging.getLogger()
            if root.level == logging.NOTSET or root.level > logging.INFO:
                root.setLevel(logging.INFO)
            root.addHandler(handler)
            self._attached_loggers.append(root)

            for name in ("h3_combo", "uvicorn.error", "huggingface_hub", "diffusers"):
                lg = logging.getLogger(name)
                if lg.level == logging.NOTSET or lg.level > logging.INFO:
                    lg.setLevel(logging.INFO)
                # 仅在 logger 显式关闭 propagate 时单独挂载，避免重复记录
                if not lg.propagate:
                    lg.addHandler(handler)
                    self._attached_loggers.append(lg)

    def close(self) -> None:
        """卸载日志处理器并安全关闭文件句柄。"""
        with self._lock:
            if self._handler is not None:
                for lg in self._attached_loggers:
                    lg.removeHandler(self._handler)
                self._attached_loggers.clear()
                self._handler.close()
                self._handler = None
            if self._fh is not None:
                try:
                    self._fh.flush()
                    self._fh.close()
                except OSError:
                    pass
                self._fh = None

    def append_record(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if record.exc_info:
            formatter = logging.Formatter()
            exc_txt = formatter.formatException(record.exc_info)
            msg = f"{msg}\n{exc_txt}" if msg else exc_txt
        level = record.levelname.upper()
        logger_name = record.name or "root"
        ts = (
            datetime.fromtimestamp(record.created, tz=UTC)
            .astimezone()
            .strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        )
        self.append_message(level=level, logger_name=logger_name, message=msg, timestamp=ts)

    def append_message(
        self,
        *,
        level: str,
        logger_name: str,
        message: str,
        timestamp: str | None = None,
    ) -> list[LogEntry]:
        """写入一条（或多行）日志到全量内存列表与磁盘文件。"""
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        lvl = level.upper()
        split_lines = message.splitlines() or [""]
        created: list[LogEntry] = []

        with self._lock:
            for sub in split_lines:
                line_no = len(self._entries) + 1
                raw = f"{ts} | {lvl:<7} | {logger_name} | {sub}"
                entry = LogEntry(
                    line=line_no,
                    timestamp=ts,
                    level=lvl,
                    logger_name=logger_name,
                    message=sub,
                    raw=raw,
                )
                self._entries.append(entry)
                created.append(entry)
                if self._fh is not None:
                    with contextlib.suppress(OSError):
                        self._fh.write(raw + "\n")
            if self._fh is not None:
                with contextlib.suppress(OSError):
                    self._fh.flush()
        return created

    def query(
        self,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
        after_line: int | None = None,
        tail: int = 200,
        limit: int = 2000,
        level: str | None = None,
        search: str | None = None,
    ) -> LogQueryResponse:
        """按起止行号、增量游标或尾部行数查询内存中的全量日志。"""
        max_limit = max(1, min(limit, 5000))
        eff_tail = max(1, min(tail, max_limit))
        lvl_filter = level.strip().upper() if level and level.strip() else None
        q_filter = search.strip().lower() if search and search.strip() else None

        with self._lock:
            total = len(self._entries)
            if total == 0:
                return LogQueryResponse(
                    log_file=str(self._log_file),
                    total_lines=0,
                    start_line=0,
                    end_line=0,
                    has_more_before=False,
                    has_more_after=False,
                    entries=(),
                )

            if after_line is not None:
                s_idx = max(after_line, 0)
                e_idx = min(total, s_idx + max_limit)
                raw_slice = self._entries[s_idx:e_idx]
            elif start_line is not None or end_line is not None:
                eff_end = total if end_line is None else min(max(end_line, 1), total)
                if start_line is None:
                    eff_start = max(1, eff_end - eff_tail + 1)
                else:
                    eff_start = min(max(start_line, 1), total)
                    if end_line is None:
                        eff_end = min(total, eff_start + max_limit - 1)
                if eff_start > eff_end:
                    raw_slice = []
                else:
                    if eff_end - eff_start + 1 > max_limit:
                        eff_end = eff_start + max_limit - 1
                    raw_slice = self._entries[eff_start - 1 : eff_end]
            else:
                eff_start = max(1, total - eff_tail + 1)
                raw_slice = self._entries[eff_start - 1 : total]

        if not raw_slice:
            return LogQueryResponse(
                log_file=str(self._log_file),
                total_lines=total,
                start_line=0,
                end_line=0,
                has_more_before=False,
                has_more_after=False,
                entries=(),
            )

        slice_start = raw_slice[0].line
        slice_end = raw_slice[-1].line

        filtered = raw_slice
        if lvl_filter and lvl_filter != "ALL":
            filtered = [e for e in filtered if e.level == lvl_filter]
        if q_filter:
            filtered = [
                e
                for e in filtered
                if q_filter in e.message.lower() or q_filter in e.logger_name.lower()
            ]

        return LogQueryResponse(
            log_file=str(self._log_file),
            total_lines=total,
            start_line=slice_start,
            end_line=slice_end,
            has_more_before=slice_start > 1,
            has_more_after=slice_end < total,
            entries=tuple(filtered),
        )
