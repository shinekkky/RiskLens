"""Trace 记录器：任务开始时建 Task，每步落 Step，结束时更新状态。

故障降级
--------
Trace 是旁路观测，不是业务结果：

- 写入 / 读取失败被捕获并降级，**不向调用方抛出**，也不改写业务状态；
- 降级只打印可观察诊断（``[trace] ...``）并设置 :attr:`degraded`，不做静默 ``pass``；
- 同一任务只接受一次终态写入，重复终态被忽略并记录诊断，避免覆盖原始失败；
- :meth:`close` 幂等。
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..config import TRACE_DB_PATH
from .storage import TraceStorage


class TraceRecorder:
    """把 Agent 执行过程持久化到 SQLite；失败时降级为 no-op。"""

    def __init__(self, db_path: Path | str = TRACE_DB_PATH, enabled: bool = True):
        self.enabled = enabled
        self.storage: TraceStorage | None = None
        self.degraded = False
        self.degradation_reasons: list[str] = []
        self._finalized: set[str] = set()
        if not enabled:
            return
        try:
            self.storage = TraceStorage(db_path)
        except Exception as exc:  # noqa: BLE001
            self._degrade("initialization", exc)

    # ------------------------------------------------------------------
    def _degrade(self, stage: str, exc: BaseException) -> None:
        self.degraded = True
        message = f"{stage}: {type(exc).__name__}: {exc}"
        self.degradation_reasons.append(message)
        print(f"[trace] 记录失败，已降级（{message}）", file=sys.stderr)

    # ------------------------------------------------------------------
    def start_task(self, user_query: str, task_type: str = "", planner: str = "") -> str:
        if not self.storage:
            return "RL-NOTRACE"
        try:
            task_id = self.storage.next_task_id()
            self.storage.create_task(task_id, user_query, task_type, planner)
            return task_id
        except Exception as exc:  # noqa: BLE001
            self._degrade("start_task", exc)
            return "RL-NOTRACE"

    def update_plan(self, task_id: str, plan: dict, planner: str, task_type: str) -> None:
        if not self.storage:
            return
        try:
            self.storage.update_task(
                task_id, plan=plan, planner=planner, task_type=task_type
            )
        except Exception as exc:  # noqa: BLE001
            self._degrade("update_plan", exc)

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
    ) -> str | None:
        if not self.storage:
            return None
        try:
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
        except Exception as exc:  # noqa: BLE001
            self._degrade("step", exc)
            return None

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
        if task_id in self._finalized:
            # 终态只写一次；重复写入不得覆盖原始结果
            print(f"[trace] 任务 {task_id} 已有终态，忽略重复写入：{status}", file=sys.stderr)
            return
        try:
            self.storage.update_task(
                task_id, status=status, summary=summary, error=error, finished=True
            )
            self._finalized.add(task_id)
        except Exception as exc:  # noqa: BLE001
            self._degrade("finish_task", exc)

    # ------------------------------------------------------------------
    def list_tasks(self, limit: int = 20) -> list[dict]:
        if not self.storage:
            return []
        try:
            return self.storage.list_tasks(limit)
        except Exception as exc:  # noqa: BLE001
            self._degrade("list_tasks", exc)
            return []

    def get_task(self, task_id: str) -> dict | None:
        if not self.storage:
            return None
        try:
            return self.storage.get_task(task_id)
        except Exception as exc:  # noqa: BLE001
            self._degrade("get_task", exc)
            return None

    def stats(self) -> dict:
        if not self.storage:
            return {"tasks": 0, "completed": 0, "failed": 0, "avg_latency_ms": 0.0}
        try:
            return self.storage.stats()
        except Exception as exc:  # noqa: BLE001
            self._degrade("stats", exc)
            return {"tasks": 0, "completed": 0, "failed": 0, "avg_latency_ms": 0.0}

    def close(self) -> None:
        if not self.storage:
            return
        try:
            self.storage.close()
        except Exception as exc:  # noqa: BLE001
            self._degrade("close", exc)
        finally:
            self.storage = None
