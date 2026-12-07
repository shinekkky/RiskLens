"""工具基类与错误分类。"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from .schemas import ToolContext, ToolResult, to_jsonable


class ToolError(Exception):
    """工具执行错误基类。"""

    error_type = "tool_failure"


class MetricNotFoundError(ToolError):
    error_type = "metric_not_found"


class EmptyDataError(ToolError):
    error_type = "empty_data"


class SchemaMismatchError(ToolError):
    error_type = "schema_mismatch"


class SecurityViolation(ToolError):
    error_type = "permission_denied"


class UnsupportedOperationError(ToolError):
    error_type = "unsupported_operation"


def classify_exception(exc: BaseException) -> str:
    """把异常映射为稳定的错误类型，供恢复策略判断是否重试。"""
    if isinstance(exc, ToolError):
        return exc.error_type
    # 延迟导入，避免工具层依赖 agent 层
    from ..db import DatabaseError, QueryTimeout
    from ..nl2sql.validator import SQLValidationError

    if isinstance(exc, QueryTimeout):
        return "timeout"
    if isinstance(exc, SQLValidationError):
        return "permission_denied"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, KeyError):
        message = str(exc)
        if "指标" in message:
            return "metric_not_found"
        if "表" in message or "维度" in message:
            return "schema_mismatch"
        return "tool_failure"
    if isinstance(exc, DatabaseError):
        message = str(exc).lower()
        if "syntax" in message:
            return "sql_syntax"
        if "timeout" in message or "locked" in message:
            return "timeout"
        if "no such table" in message or "no such column" in message:
            return "schema_mismatch"
        return "query_error"
    if isinstance(exc, ValueError):
        return "tool_failure"
    return "tool_failure"


class BaseTool(ABC):
    """所有工具的抽象基类。

    子类只需实现 ``run``，``execute`` 负责计时、异常归一化与统一返回结构。
    """

    name: str = ""
    description: str = ""
    input_schema: dict[str, Any] = {}

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        started = time.perf_counter()
        try:
            result = self.run(arguments or {}, context)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                error_type=classify_exception(exc),
                execution_time=(time.perf_counter() - started) * 1000,
            )
        result.tool_name = self.name
        result.data = to_jsonable(result.data)
        result.execution_time = (time.perf_counter() - started) * 1000
        return result

    @abstractmethod
    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        raise NotImplementedError

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


def evidence_payload(records: list[dict], limit: int = 200) -> tuple[list[dict], bool]:
    """限制写入证据的记录数，避免大结果集撑爆 Trace / 报告。"""
    if len(records) <= limit:
        return records, False
    return records[:limit], True
