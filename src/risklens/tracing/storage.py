"""Trace 持久化：SQLite 中的 agent_tasks / agent_steps。"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from .models import StepRecord, TaskRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_tasks (
    task_id         TEXT PRIMARY KEY,
    user_query      TEXT NOT NULL,
    task_type       TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'running',
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    planner         TEXT NOT NULL DEFAULT '',
    plan_json       TEXT NOT NULL DEFAULT '',
    summary         TEXT NOT NULL DEFAULT '',
    error           TEXT,
    step_count      INTEGER NOT NULL DEFAULT 0,
    total_latency_ms REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS agent_steps (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    step_id         TEXT NOT NULL,
    task_id         TEXT NOT NULL,
    step_type       TEXT NOT NULL,
    tool_name       TEXT NOT NULL DEFAULT '',
    input_json      TEXT NOT NULL DEFAULT '{}',
    output_summary  TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'success',
    latency_ms      REAL NOT NULL DEFAULT 0,
    error           TEXT,
    attempt         INTEGER NOT NULL DEFAULT 1,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES agent_tasks(task_id)
);

CREATE INDEX IF NOT EXISTS idx_steps_task ON agent_steps(task_id, id);
CREATE INDEX IF NOT EXISTS idx_tasks_started ON agent_tasks(started_at DESC);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _loads(value: str | None):
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


class TraceStorage:
    """独立于只读分析库的 Trace 存储；使用普通读写连接。"""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # 任务
    # ------------------------------------------------------------------
    def next_task_id(self) -> str:
        row = self._conn.execute(
            "SELECT task_id FROM agent_tasks ORDER BY task_id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return "RL-0001"
        try:
            number = int(str(row["task_id"]).split("-")[-1]) + 1
        except ValueError:
            number = 1
        return f"RL-{number:04d}"

    def create_task(
        self,
        task_id: str,
        user_query: str,
        task_type: str = "",
        planner: str = "",
    ) -> TaskRecord:
        record = TaskRecord(
            task_id=task_id,
            user_query=user_query,
            task_type=task_type,
            planner=planner,
            started_at=_now(),
        )
        self._conn.execute(
            """
            INSERT INTO agent_tasks
                (task_id, user_query, task_type, status, started_at, planner)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (record.task_id, record.user_query, record.task_type, record.status,
             record.started_at, record.planner),
        )
        self._conn.commit()
        return record

    def update_task(
        self,
        task_id: str,
        *,
        task_type: Optional[str] = None,
        status: Optional[str] = None,
        planner: Optional[str] = None,
        plan: Optional[dict] = None,
        summary: Optional[str] = None,
        error: Optional[str] = None,
        finished: bool = False,
    ) -> None:
        fields: list[str] = []
        params: list = []
        if task_type is not None:
            fields.append("task_type = ?")
            params.append(task_type)
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if planner is not None:
            fields.append("planner = ?")
            params.append(planner)
        if plan is not None:
            fields.append("plan_json = ?")
            params.append(_dumps(plan))
        if summary is not None:
            fields.append("summary = ?")
            params.append(summary)
        if error is not None:
            fields.append("error = ?")
            params.append(error)
        if finished:
            fields.append("finished_at = ?")
            params.append(_now())
            fields.append(
                "total_latency_ms = (julianday(?) - julianday(started_at)) * 86400000"
            )
            params.append(_now())
        if not fields:
            return
        params.append(task_id)
        self._conn.execute(
            f"UPDATE agent_tasks SET {', '.join(fields)} WHERE task_id = ?", params
        )
        self._conn.execute(
            """UPDATE agent_tasks SET step_count =
               (SELECT COUNT(*) FROM agent_steps WHERE task_id = ?)
               WHERE task_id = ?""",
            (task_id, task_id),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # 步骤
    # ------------------------------------------------------------------
    def add_step(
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
    ) -> StepRecord:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM agent_steps WHERE task_id = ?", (task_id,)
        ).fetchone()
        step_id = f"{task_id}-S{int(row['n']) + 1:02d}"
        record = StepRecord(
            step_id=step_id,
            task_id=task_id,
            step_type=step_type,
            tool_name=tool_name,
            input=input or {},
            output_summary=output_summary,
            status=status,
            latency_ms=latency_ms,
            error=error,
            attempt=attempt,
            created_at=_now(),
        )
        self._conn.execute(
            """
            INSERT INTO agent_steps
                (step_id, task_id, step_type, tool_name, input_json,
                 output_summary, status, latency_ms, error, attempt, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.step_id,
                record.task_id,
                record.step_type,
                record.tool_name,
                _dumps(record.input),
                record.output_summary,
                record.status,
                record.latency_ms,
                record.error,
                record.attempt,
                record.created_at,
            ),
        )
        self._conn.execute(
            "UPDATE agent_tasks SET step_count = step_count + 1 WHERE task_id = ?",
            (task_id,),
        )
        self._conn.commit()
        return record

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def list_tasks(self, limit: int = 20) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM agent_tasks ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._task_row(row) for row in rows]

    def get_task(self, task_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM agent_tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        if row is None:
            return None
        task = self._task_row(row)
        task["steps"] = self.get_steps(task_id)
        return task

    def get_steps(self, task_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM agent_steps WHERE task_id = ? ORDER BY id", (task_id,)
        ).fetchall()
        return [
            {
                "step_id": row["step_id"],
                "task_id": row["task_id"],
                "step_type": row["step_type"],
                "tool_name": row["tool_name"],
                "input": _loads(row["input_json"]) or {},
                "output_summary": row["output_summary"],
                "status": row["status"],
                "latency_ms": round(float(row["latency_ms"]), 3),
                "error": row["error"],
                "attempt": int(row["attempt"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def stats(self) -> dict:
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS tasks,
                   SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed,
                   SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                   AVG(total_latency_ms) AS avg_latency
            FROM agent_tasks
            """
        ).fetchone()
        return {
            "tasks": int(row["tasks"] or 0),
            "completed": int(row["completed"] or 0),
            "failed": int(row["failed"] or 0),
            "avg_latency_ms": float(row["avg_latency"] or 0.0),
        }

    @staticmethod
    def _task_row(row: sqlite3.Row) -> dict:
        return {
            "task_id": row["task_id"],
            "user_query": row["user_query"],
            "task_type": row["task_type"],
            "status": row["status"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "planner": row["planner"],
            "plan": _loads(row["plan_json"]),
            "summary": row["summary"],
            "error": row["error"],
            "step_count": int(row["step_count"]),
            "total_latency_ms": round(float(row["total_latency_ms"]), 3),
        }
