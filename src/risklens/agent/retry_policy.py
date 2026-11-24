"""重试策略与任务执行预算。"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import MAX_RETRIES_PER_TOOL, MAX_STEPS, MAX_TASK_SECONDS

# 不可重试的错误：安全边界、空数据与验证失败都不应通过反复尝试绕过
NON_RETRYABLE = {
    "permission_denied",
    "empty_data",
    "validation_failed",
    "contradiction",
}

RETRYABLE = {
    "query_error",
    "timeout",
    "tool_failure",
    "sql_syntax",
}

REPLANNABLE = {
    "metric_not_found",
    "schema_mismatch",
    "unsupported_operation",
}


@dataclass
class RetryPolicy:
    max_retries_per_tool: int = MAX_RETRIES_PER_TOOL
    max_steps: int = MAX_STEPS
    max_seconds: float = MAX_TASK_SECONDS

    def can_retry(self, attempt: int) -> bool:
        """attempt 从 1 开始；最多重试 max_retries_per_tool 次。"""
        return attempt <= self.max_retries_per_tool

    def budget_ok(self, step_count: int, elapsed_seconds: float) -> tuple[bool, str]:
        if step_count >= self.max_steps:
            return False, f"已达到最大执行步数 {self.max_steps}"
        if elapsed_seconds >= self.max_seconds:
            return False, f"已达到最大执行时间 {self.max_seconds:.0f}s"
        return True, ""

    @staticmethod
    def is_retryable(error_type: str) -> bool:
        return error_type in RETRYABLE

    @staticmethod
    def is_replannable(error_type: str) -> bool:
        return error_type in REPLANNABLE

    @staticmethod
    def is_non_retryable(error_type: str) -> bool:
        return error_type in NON_RETRYABLE
