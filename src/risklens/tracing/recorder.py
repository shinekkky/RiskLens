"""Trace 记录器：任务开始时建 Task，每步落 Step，结束时更新状态。"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from ..config import TRACE_DB_PATH
from .storage import TraceStorage


class TraceRecorder:
    """把 Agent 执行过程持久化到 SQLite。

    Trace 写入失败不应阻断业务分析：初始化失败时自动降级为 no-op。
    """

    def __init__(self, db_path: Path | str = TRACE_DB_PATH, enabled: bool = True):
        self.enabled = enabled
        self.storage: Optional[TraceStorage] = None
        if not enabled:
            return
        try:
            self.storage = TraceStorage(db_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[trace] 初始化失败，已降级为无 Trace 模式：{exc}", file=sys.stderr)
            self.enabled = False

    def start_task(self, user_query: str, task_type: str = "", planner: str = "") -> str:
        if not self.storage:
            return "RL-NOTRACE"
        task_id = self.storage.next_task_id()
        self.storage.create_task(task_id, user_query, task_type, planner)
        return task_id

    def update_plan(self, task_id: str, plan: dict, planner: str, task_type: str) -> None:
        if not self.storage:
            return
        self.storage.update_task(
            task_id, plan=plan, planner=planner, task_type=task_type
        )

    def step(
        self,
        task_id: str,
        step_type: str,
        *,
        tool_name: str = "",
        input: dict | None = None,
        output_summary: str = "",
        status: str = "success",
        latency_ms: float = 0.0,
        error: str | None = None,
        attempt: int = 1,
    ) -> Optional[str]:
        if not self.storage:
            return None
        record = self.storage.add_step(
            task_id,
            step_type,
            tool_name=tool_name,
            input=input,
            output_summary=output_summary,
            status=status,
            latency_ms=latency_ms,
            error=error,
            attempt=attempt,
        )
        return record.step_id

    def finish_task(
        self,
        task_id: str,
        status: str,
        *,
        summary: str = "",
        error: str | None = None,
    ) -> None:
        if not self.storage:
            return
        self.storage.update_task(
            task_id, status=status, summary=summary, error=error, finished=True
        )

    def list_tasks(self, limit: int = 20) -> list[dict]:
        return self.storage.list_tasks(limit) if self.storage else []

    def get_task(self, task_id: str) -> Optional[dict]:
        return self.storage.get_task(task_id) if self.storage else None

    def stats(self) -> dict:
        if not self.storage:
            return {"tasks": 0, "completed": 0, "failed": 0, "avg_latency_ms": 0.0}
        return self.storage.stats()

    def close(self) -> None:
        if self.storage:
            self.storage.close()
