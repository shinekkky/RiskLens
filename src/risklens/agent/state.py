"""Agent 状态：分析计划、结构化结论、执行状态与最终结果。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..analysis.validation import ValidationResult  # noqa: F401  (类型文档用)
from ..semantic.catalog import get_metric
from ..tools.schemas import EvidenceStore, ToolResult
from ..utils import month_range, shift_month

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
    status: str = "running"
    started_at: float = field(default_factory=time.perf_counter)
    step_count: int = 0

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

    def facts(self) -> list[dict]:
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
