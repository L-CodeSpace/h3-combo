from __future__ import annotations


class SchedulerError(Exception):
    """任务调度与产物隔离异常基类。"""


class JobNotFoundError(SchedulerError):
    """指定的任务 ID 不存在时抛出。"""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        super().__init__(f"未找到任务 '{job_id}'。")


class ArtifactNotFoundError(SchedulerError):
    """指定 job_id 下不存在对应产物文件时抛出。"""

    def __init__(self, job_id: str, filename: str) -> None:
        self.job_id = job_id
        self.filename = filename
        super().__init__(f"任务 '{job_id}' 下不存在产物文件 '{filename}'。")


class BenchmarkBusyError(SchedulerError):
    """对比测试与日常生成冲突，或队列未空闲时抛出。"""
