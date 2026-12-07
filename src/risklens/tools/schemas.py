"""工具层统一数据结构：ToolResult / Evidence / ToolContext。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional


def to_jsonable(value: Any) -> Any:
    """把 numpy / pandas 标量与 NaN 转成可 JSON 序列化的 Python 值。"""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if hasattr(value, "item"):  # numpy 标量
        try:
            return to_jsonable(value.item())
        except (ValueError, TypeError):
            pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (ValueError, TypeError):
            pass
    return value


@dataclass
class ToolResult:
    """所有工具的统一返回结构。"""

    tool_name: str
    success: bool
    data: dict = field(default_factory=dict)
    error: Optional[str] = None
    error_type: Optional[str] = None
    execution_time: float = 0.0
    evidence_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "error_type": self.error_type,
            "execution_time": round(self.execution_time, 3),
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass
class Evidence:
    """一条可回放的证据：工具、参数、SQL、结果与指标口径快照。"""

    evidence_id: str
    task_id: str
    tool_name: str
    metric_id: str
    args: dict
    sql: str
    params: list
    data: dict
    values: dict
    definition: dict
    created_at: str

    def to_dict(self) -> dict:
        return {
            "evidence_id": self.evidence_id,
            "task_id": self.task_id,
            "tool_name": self.tool_name,
            "metric_id": self.metric_id,
            "args": self.args,
            "sql": self.sql,
            "params": list(self.params),
            "data": self.data,
            "values": self.values,
            "definition": self.definition,
            "created_at": self.created_at,
        }


class EvidenceStore:
    """任务级证据仓库；evidence_id 从 EV-0001 开始编号。"""

    def __init__(self) -> None:
        self._items: dict[str, Evidence] = {}
        self._counter = 0

    def add(
        self,
        *,
        task_id: str,
        tool_name: str,
        metric_id: str = "",
        args: dict | None = None,
        sql: str = "",
        params: list | None = None,
        data: dict | None = None,
        values: dict | None = None,
        definition: dict | None = None,
    ) -> Evidence:
        self._counter += 1
        evidence = Evidence(
            evidence_id=f"EV-{self._counter:04d}",
            task_id=task_id,
            tool_name=tool_name,
            metric_id=metric_id,
            args=to_jsonable(args or {}),
            sql=sql,
            params=list(params or []),
            data=to_jsonable(data or {}),
            values=to_jsonable(values or {}),
            definition=to_jsonable(definition or {}),
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        self._items[evidence.evidence_id] = evidence
        return evidence

    def get(self, evidence_id: str) -> Optional[Evidence]:
        return self._items.get(evidence_id)

    def require(self, evidence_id: str) -> Evidence:
        evidence = self.get(evidence_id)
        if evidence is None:
            raise KeyError(f"证据不存在：{evidence_id}")
        return evidence

    def all(self) -> list[Evidence]:
        return list(self._items.values())

    def by_tool(self, tool_name: str) -> list[Evidence]:
        return [e for e in self._items.values() if e.tool_name == tool_name]

    def latest(self) -> Optional[Evidence]:
        if not self._items:
            return None
        return list(self._items.values())[-1]

    def to_dicts(self) -> list[dict]:
        return [e.to_dict() for e in self._items.values()]


@dataclass
class ToolContext:
    """工具执行上下文（只读数据库 + 任务级证据仓库）。"""

    db_path: Path
    data_start: str
    data_end: str
    evidence: EvidenceStore
    task_id: str
    #: 故障注入钩子（仅采集端使用）。返回 None 表示正常执行；
    #: 抛出异常则模拟一次真实的工具失败，走既有错误分类与恢复链路。
    fault_hook: Optional[Callable[[str, dict], None]] = None

    def add_evidence(self, **kwargs: Any) -> Evidence:
        return self.evidence.add(task_id=self.task_id, **kwargs)
