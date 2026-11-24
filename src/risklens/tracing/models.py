"""Trace 数据模型：Task 层与 Step 层。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TaskRecord:
    task_id: str
    user_query: str
    task_type: str = ""
    status: str = "running"          # running / completed / partial / failed
    started_at: str = ""
    finished_at: Optional[str] = None
    planner: str = ""                # llm / rules
    plan_json: str = ""
    summary: str = ""
    error: Optional[str] = None
    step_count: int = 0
    total_latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "user_query": self.user_query,
            "task_type": self.task_type,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "planner": self.planner,
            "plan_json": self.plan_json,
            "summary": self.summary,
            "error": self.error,
            "step_count": self.step_count,
            "total_latency_ms": round(self.total_latency_ms, 3),
        }


@dataclass
class StepRecord:
    step_id: str
    task_id: str
    step_type: str                   # planning / tool / validation / recovery / report
    tool_name: str = ""
    input: dict = field(default_factory=dict)
    output_summary: str = ""
    status: str = "success"          # success / failed / skipped / retried
    latency_ms: float = 0.0
    error: Optional[str] = None
    attempt: int = 1
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "task_id": self.task_id,
            "step_type": self.step_type,
            "tool_name": self.tool_name,
            "input": self.input,
            "output_summary": self.output_summary,
            "status": self.status,
            "latency_ms": round(self.latency_ms, 3),
            "error": self.error,
            "attempt": self.attempt,
            "created_at": self.created_at,
        }
