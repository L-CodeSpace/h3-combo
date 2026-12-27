from __future__ import annotations

import time
from typing import Any

from h3_combo.catalog import ComponentId, StorageTier
from h3_combo.scheduler.activity import ActivityPhase, ServerActivityTracker


def make_hf_tqdm_class(
    *,
    activity: ServerActivityTracker,
    component_id: ComponentId,
    component_name: str,
    target_tier: StorageTier,
    min_interval_s: float = 0.2,
) -> type[Any]:
    """构造兼容 huggingface_hub.snapshot_download 的 tqdm 进度回调类。

    自动节流并将实时下载文件名、已下载 GB / 总 GB、下载速度（MB/s）与 ETA
    推送到 ServerActivityTracker。
    """

    class _ActivityTqdm:
        def __init__(
            self,
            iterable: Any = None,
            *args: Any,
            desc: str | None = None,
            total: float | None = None,
            initial: float = 0.0,
            unit: str = "B",
            disable: bool = False,
            **kwargs: Any,
        ) -> None:
            del args, kwargs
            self._iterable = iterable
            self.desc = str(desc or "").strip()
            self.total = float(total) if total is not None else 0.0
            self.n = float(initial or 0.0)
            self.unit = str(unit or "B")
            self.disable = bool(disable)
            self._start_ts = time.monotonic()
            self._last_emit = 0.0
            if not self.disable and self.total > 0 and self.unit == "B":
                self._emit(force=True)

        def __iter__(self) -> Any:
            if self._iterable is None:
                return iter(())
            for item in self._iterable:
                yield item
                self.update(1)

        def __enter__(self) -> _ActivityTqdm:
            return self

        def __exit__(self, *exc_info: Any) -> None:
            self.close()

        def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
            del refresh
            if desc is not None:
                self.desc = str(desc).strip()

        def update(self, n: float = 1.0) -> None:
            self.n += float(n)
            if not self.disable and self.total > 0 and self.unit == "B":
                self._emit(force=self.n >= self.total)

        def refresh(self) -> None:
            if not self.disable and self.total > 0 and self.unit == "B":
                self._emit(force=False)

        def close(self) -> None:
            if not self.disable and self.total > 0 and self.unit == "B":
                self._emit(force=True)

        @staticmethod
        def get_lock() -> Any:
            return None

        @staticmethod
        def set_lock(lock: Any) -> None:
            del lock

        def _emit(self, *, force: bool) -> None:
            now = time.monotonic()
            if not force and (now - self._last_emit) < min_interval_s:
                return
            self._last_emit = now

            elapsed = max(now - self._start_ts, 0.001)
            progress = min(max(self.n / self.total, 0.0), 1.0) if self.total > 0 else 0.0
            dl_gb = self.n / (1024**3)
            tot_gb = self.total / (1024**3)
            speed_mb_s = (self.n / (1024**2)) / elapsed
            remain_bytes = max(self.total - self.n, 0.0)
            eta_s = (remain_bytes / (1024**2)) / speed_mb_s if speed_mb_s > 0.05 else None
            fname = self.desc or "weights.safetensors"
            pct = progress * 100.0

            activity.update_loader(
                phase=ActivityPhase.DOWNLOADING,
                component_id=component_id,
                component_name=component_name,
                filename=fname,
                progress=progress,
                downloaded_gb=dl_gb,
                total_gb=tot_gb,
                speed_mb_s=speed_mb_s,
                eta_seconds=eta_s,
                target_tier=target_tier,
                message=(
                    f"正在下载 {component_name}（{fname} · {pct:.1f}% · "
                    f"{dl_gb:.2f}/{tot_gb:.2f} GB · {speed_mb_s:.1f} MB/s）"
                ),
            )

    return _ActivityTqdm
