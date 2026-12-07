"""Agent 状态：分析计划、结构化结论、执行状态与最终结果。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ..analysis.validation import ValidationResult  # noqa: F401  (类型文档用)
from ..semantic.catalog import get_metric
from ..tools.schemas import EvidenceStore, ToolResult
from ..utils import month_range, shift_month


class TaskStatus(str, Enum):
    """任务终态。

    ``running`` 是唯一非终态；进入任一终态后不可逆（见 :meth:`AgentState.finish`）。
    继承 ``str`` 以兼容既有字符串比较（``status == "completed"``）。
    """

    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


TERMINAL_STATUSES: frozenset[TaskStatus] = frozenset(
    {
        TaskStatus.COMPLETED,
        TaskStatus.PARTIAL,
        TaskStatus.FAILED,
        TaskStatus.TIMED_OUT,
        TaskStatus.CANCELLED,
    }
)


#: 证据校验状态（与任务执行状态分开）
VALIDATION_VERIFIED = "verified"
VALIDATION_UNVERIFIED = "unverified"
VALIDATION_REJECTED = "rejected"
VALIDATION_ERROR = "verification_error"

#: 报告交付状态
REPORT_GENERATED = "generated"
REPORT_SKIPPED = "skipped"
REPORT_FAILED = "failed"

FINDING_FACT = "verified_fact"
FINDING_CAUSE = "possible_cause"
FINDING_HYPOTHESIS = "hypothesis"
FINDING_ACTION = "action"

FINDING_LABELS = {
    FINDING_FACT: "已验证的数据事实",
    FINDING_CAUSE: "基于数据的可能原因",
    FINDING_HYPOTHESIS: "需要进一步核实的业务假设",
    FINDING_ACTION: "建议采取的动作",
}


@dataclass
class AnalysisPlan:
    task_type: str
    metric_id: str
    filters: dict = field(default_factory=dict)
    dimensions: list[str] = field(default_factory=list)
    months: int = 3
    required_tools: list[str] = field(default_factory=list)
    rationale: str = ""
    planner: str = "rules"
    start_month: str | None = None
    end_month: str | None = None

    def to_dict(self) -> dict:
        return {
            "task_type": self.task_type,
            "metric_id": self.metric_id,
            "filters": dict(self.filters),
            "dimensions": list(self.dimensions),
            "months": self.months,
            "required_tools": list(self.required_tools),
            "rationale": self.rationale,
            "planner": self.planner,
            "start_month": self.start_month,
            "end_month": self.end_month,
        }

    def windows(self, data_start: str, data_end: str) -> dict:
        """计算当期、基期与趋势窗口。"""
        if self.start_month and self.end_month:
            current_start = max(self.start_month, data_start)
            current_end = min(self.end_month, data_end)
        else:
            months = max(1, min(int(self.months), 36))
            current_end = data_end
            current_start = max(shift_month(current_end, -(months - 1)), data_start)
        span = max(1, len(month_range(current_start, current_end)))
        base_end = shift_month(current_start, -1)
        base_start = max(shift_month(base_end, -(span - 1)), data_start)
        if base_start > base_end:
            base_start, base_end = data_start, data_start
        trend_months = max(12, span)
        trend_start = max(shift_month(current_end, -(trend_months - 1)), data_start)
        return {
            "base_start": base_start,
            "base_end": base_end,
            "current_start": current_start,
            "current_end": current_end,
            "trend_start": trend_start,
            "trend_end": current_end,
            "months": span,
        }


@dataclass
class Finding:
    text: str
    kind: str
    evidence_ids: list[str] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "kind": self.kind,
            "kind_label": FINDING_LABELS.get(self.kind, self.kind),
            "evidence_ids": list(self.evidence_ids),
            "claims": list(self.claims),
        }


@dataclass
class AgentState:
    task_id: str
    question: str
    plan: AnalysisPlan
    data_start: str
    data_end: str
    planner: str = "rules"
    windows: dict = field(default_factory=dict)
    evidence: EvidenceStore = field(default_factory=EvidenceStore)
    results: dict[str, ToolResult] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    validation: dict | None = None
    errors: list[dict] = field(default_factory=list)
    retries: list[dict] = field(default_factory=list)
    #: 每个已执行工具步骤的摘要，供失败预测构造「决策时点之前」的历史特征
    step_log: list[dict] = field(default_factory=list)
    #: 每次风险决策的快照（特征 + 判定），供采集端配对特征与执行结果
    risk_decisions: list[dict] = field(default_factory=list)
    replanned: bool = False
    charts: dict = field(default_factory=dict)
    report_md: str = ""
    report_path: Path | None = None
    status: TaskStatus = TaskStatus.RUNNING
    started_at: float = field(default_factory=time.perf_counter)
    step_count: int = 0
    #: 证据校验状态；与任务执行状态分离，任务失败不会因此被“升级”
    validation_status: str = ""
    #: 报告交付状态；报告失败不改变任务终态
    report_status: str = ""
    #: 非致命降级（辅助工具失败、软预算等）；最终可判为 partial
    degraded: bool = False
    degraded_reasons: list[str] = field(default_factory=list)
    #: 进入终态的原因（异常摘要或降级说明）
    finish_reason: str = ""
    #: 任务级错误摘要（不改写状态）
    error: str | None = None

    @property
    def metric(self):
        return get_metric(self.plan.metric_id)

    def add_finding(self, finding: Finding) -> None:
        self.findings.append(finding)

    def add_error(self, *, tool: str, error_type: str, message: str, action: str) -> None:
        self.errors.append(
            {"tool": tool, "error_type": error_type, "message": message, "action": action}
        )

    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.started_at

    def result(self, tool_name: str) -> ToolResult | None:
        return self.results.get(tool_name)

    def degrade(self, reason: str) -> None:
        """记录非致命降级，最终状态由收尾逻辑判定为 ``partial``。"""
        self.degraded = True
        if reason:
            self.degraded_reasons.append(str(reason))

    def finish(self, status: TaskStatus | str, *, reason: str = "") -> bool:
        """进入终态。终态不可逆：重复或冲突写入被拒绝并返回 ``False``。

        调用方不允许通过再次赋值覆盖终态；这里返回布尔值，由调用方记录诊断。
        """
        target = TaskStatus(status)
        if target is TaskStatus.RUNNING:
            raise ValueError("不能 finish 到 running")
        if self.status is not TaskStatus.RUNNING:
            return False
        self.status = target
        if reason:
            self.finish_reason = str(reason)
        if target in (TaskStatus.FAILED, TaskStatus.TIMED_OUT, TaskStatus.CANCELLED):
            self.error = self.error or self.finish_reason or target.value
        return True

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def record_step(
        self,
        *,
        tool_name: str,
        status: str,
        error_type: str = "",
        latency_ms: float = 0.0,
        row_count: int = 0,
        attempt: int = 1,
        recovered: bool = False,
    ) -> None:
        """记录一步的执行摘要（供失败预测使用）。"""
        self.step_log.append(
            {
                "tool_name": tool_name,
                "status": status,
                "error_type": error_type,
                "latency_ms": latency_ms,
                "row_count": row_count,
                "attempt": attempt,
                "recovered": recovered,
            }
        )


@dataclass
class AgentResult:
    task_id: str
    question: str
    status: str
    planner: str
    plan: dict
    metric: dict
    window: dict
    findings: list[dict]
    recommendations: list[str]
    validation: dict | None
    report_md: str
    report_path: Path | None
    trace: list[dict]
    evidence: list[dict]
    tool_results: dict[str, dict]
    charts: dict = field(default_factory=dict)
    error: str | None = None
    data_start: str = ""
    data_end: str = ""
    #: 风险决策快照（决策时点特征 + 判定）
    risk_decisions: list[dict] = field(default_factory=list)
    #: 证据校验 / 报告交付状态（与执行状态分离）
    validation_status: str = ""
    report_status: str = ""
    finish_reason: str = ""
    #: 结构化错误记录（工具 / 恢复 / 验证），保持与 Trace 摘要一致的诊断信息
    errors: list[dict] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.validation_status == VALIDATION_VERIFIED

    def facts(self) -> list[dict]:
        """只有通过证据校验的数字才返回为“已验证事实”。"""
        if self.validation_status and not self.verified:
            return []
        return [f for f in self.findings if f["kind"] == FINDING_FACT]

    def possible_causes(self) -> list[dict]:
        return [f for f in self.findings if f["kind"] == FINDING_CAUSE]

    def hypotheses(self) -> list[dict]:
        return [f for f in self.findings if f["kind"] == FINDING_HYPOTHESIS]

    def actions(self) -> list[dict]:
        return [f for f in self.findings if f["kind"] == FINDING_ACTION]

    def summary(self) -> str:
        lines = [
            f"任务：{self.task_id} ｜ 状态：{self.status} ｜ 规划器：{self.planner}",
            f"问题：{self.question}",
        ]
        if self.findings:
            lines.append("结论：")
            for index, finding in enumerate(self.findings, 1):
                if finding["kind"] == FINDING_ACTION:
                    continue
                lines.append(f"  {index}. [{finding['kind_label']}] {finding['text']}")
        if self.recommendations:
            lines.append("建议：")
            for index, item in enumerate(self.recommendations, 1):
                lines.append(f"  {index}. {item}")
        if self.validation:
            lines.append(
                f"证据校验：{self.validation['status']} ｜ "
                f"覆盖率 {self.validation['evidence_coverage']:.1%} ｜ "
                f"无法复算 claim {self.validation['unsupported_claims']}/{self.validation['total_claims']}"
            )
        return "\n".join(lines)


def findings_to_dicts(findings: list[Finding]) -> list[dict]:
    return [finding.to_dict() for finding in findings]


def apply_plan_metric(plan: AnalysisPlan) -> None:
    """兜底：确保计划中的指标存在，并清理不支持维度。"""
    metric = get_metric(plan.metric_id)
    plan.dimensions = [
        dim
        for dim in plan.dimensions
        if dim == "customer_cohort" or dim in metric.dimensions
    ]
    plan.filters = {
        key: value for key, value in plan.filters.items() if key in metric.dimensions
    }


def ensure_jsonable(value: Any) -> Any:
    from ..tools.schemas import to_jsonable

    return to_jsonable(value)
