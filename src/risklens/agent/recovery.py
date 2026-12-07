"""错误恢复：按错误类型决定重试、重规划或停止。

原则：不是所有失败都应该重试。
- 只读权限 / 白名单校验失败：直接拒绝，绝不尝试绕过安全边界。
- 数据为空：停止错误归因，明确说明证据不足。
- SQL 语法 / Schema 不匹配 / 指标不存在：重新规划，而不是盲目重试。
- 查询超时 / 临时工具失败：最多重试 2 次，并缩小时间窗口。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..utils import month_range, shift_month
from .retry_policy import RetryPolicy

ACTION_RETRY = "retry"
ACTION_REPLAN = "replan"
ACTION_STOP = "stop"


@dataclass
class RecoveryDecision:
    action: str
    reason: str
    modified_arguments: dict = field(default_factory=dict)
    #: 该恢复是否保持原始业务语义。改变过滤、窗口、指标、维度的恢复必须标记为
    #: False，执行器会拒绝应用，避免把「范围变了的结果」冒充原任务成功。
    equivalent: bool = True
    semantic_changes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "reason": self.reason,
            "modified_arguments": self.modified_arguments,
            "equivalent": self.equivalent,
            "semantic_changes": list(self.semantic_changes),
        }


def _shrink_window(start: str, end: str) -> tuple[str, str]:
    try:
        months = len(month_range(start, end))
    except ValueError:
        return start, end
    if months <= 1:
        return start, end
    new_months = max(1, months // 2)
    return shift_month(end, -(new_months - 1)), end


class RecoveryManager:
    def __init__(self, policy: Optional[RetryPolicy] = None):
        self.policy = policy or RetryPolicy()

    def decide(
        self,
        *,
        error_type: str,
        tool_name: str,
        attempt: int,
        arguments: dict,
        message: str = "",
    ) -> RecoveryDecision:
        error_type = error_type or "tool_failure"

        if error_type == "permission_denied":
            return RecoveryDecision(
                ACTION_STOP,
                "安全边界拒绝：只读 / 白名单校验失败，禁止重试绕过",
            )

        if error_type == "empty_data":
            return RecoveryDecision(
                ACTION_STOP,
                "查询结果为空：停止错误归因，明确说明证据不足",
            )

        if error_type in ("validation_failed", "contradiction"):
            return RecoveryDecision(
                ACTION_STOP,
                "分析结果矛盾或校验失败：停止输出结论，需补充查询或人工复核",
            )

        if error_type == "metric_not_found":
            return RecoveryDecision(
                ACTION_REPLAN,
                "指标不存在：重新检索指标目录并回退到默认指标",
            )

        if error_type in ("schema_mismatch", "sql_syntax"):
            return RecoveryDecision(
                ACTION_REPLAN,
                f"{error_type}：重新检索表结构 / 重新规划 SQL",
            )

        if error_type == "unsupported_operation":
            return RecoveryDecision(
                ACTION_REPLAN,
                "工具不支持该指标操作：降级为指标查询或趋势分析",
            )

        if error_type in ("timeout", "query_error"):
            if self.policy.can_retry(attempt):
                modified = dict(arguments)
                if modified.get("start") and modified.get("end"):
                    modified["start"], modified["end"] = _shrink_window(
                        modified["start"], modified["end"]
                    )
                for prefix in ("base", "current"):
                    start_key, end_key = f"{prefix}_start", f"{prefix}_end"
                    if modified.get(start_key) and modified.get(end_key):
                        modified[start_key], modified[end_key] = _shrink_window(
                            modified[start_key], modified[end_key]
                        )
                changes = [
                    key
                    for key in modified
                    if key in arguments and modified.get(key) != arguments.get(key)
                ]
                return RecoveryDecision(
                    ACTION_RETRY,
                    f"{error_type}：缩小查询窗口后重试（第 {attempt} 次）",
                    modified,
                    equivalent=not changes,
                    semantic_changes=[f"window_shrunk:{key}" for key in changes],
                )
            return RecoveryDecision(
                ACTION_STOP,
                f"{error_type}：已达到最大重试次数 {self.policy.max_retries_per_tool}",
            )

        if error_type == "tool_failure":
            if self.policy.can_retry(attempt):
                return RecoveryDecision(
                    ACTION_RETRY,
                    f"工具执行失败：重试（第 {attempt} 次）",
                    dict(arguments),
                )
            return RecoveryDecision(
                ACTION_STOP,
                f"工具执行失败：已达到最大重试次数 {self.policy.max_retries_per_tool}",
            )

        return RecoveryDecision(
            ACTION_STOP,
            f"未知错误类型 {error_type}：为安全起见停止执行",
        )

    def shrink_for_replan(self, arguments: dict) -> dict:
        modified = dict(arguments)
        if modified.get("start") and modified.get("end"):
            modified["start"], modified["end"] = _shrink_window(
                modified["start"], modified["end"]
            )
        return modified
