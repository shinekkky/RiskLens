"""结果验证：用独立 Python 逻辑核对报告结论，而不是让模型自证。

五项检查
--------
1. 数值验证：报告 claim 的数值是否与证据中的结果一致。
2. 口径验证：证据引用的指标定义是否仍与语义层目录一致。
3. 时间验证：基期与当期是否合法、不重叠、落在数据范围内。
4. 归因验证：风险效应 + 结构效应 + 交互效应是否等于总体变化。
5. 证据验证：重要结论是否都能追溯到 evidence_id。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from ..semantic.catalog import get_metric
from ..utils import resolve_path

if TYPE_CHECKING:  # 仅用于类型标注，避免 analysis <-> tools 循环导入
    from ..tools.schemas import Evidence, EvidenceStore

CRITICAL_CHECKS = ("numeric_consistency", "metric_definition", "time_window", "attribution_identity")


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "issues": list(self.issues),
        }


@dataclass
class ValidationResult:
    checks: list[CheckResult]
    evidence_coverage: float
    unsupported_claims: int
    total_claims: int
    status: str
    issues: list[str]

    def to_dict(self) -> dict:
        return {
            "checks": [c.to_dict() for c in self.checks],
            "evidence_coverage": round(self.evidence_coverage, 4),
            "unsupported_claims": self.unsupported_claims,
            "total_claims": self.total_claims,
            "status": self.status,
            "issues": list(self.issues),
        }

    def failed_checks(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]


def _claim_value(evidence: Evidence, path: str) -> Any:
    value = resolve_path(evidence.values, path)
    if value is None:
        value = resolve_path(evidence.data, path)
    return value


def _numeric_equal(left: Any, right: Any) -> bool:
    try:
        lval = float(left)
        rval = float(right)
    except (TypeError, ValueError):
        return left == right
    return abs(lval - rval) <= max(1e-9, abs(rval) * 1e-8)


def _check_numeric(findings: list[dict], evidence: "EvidenceStore") -> tuple[CheckResult, int, int]:
    issues: list[str] = []
    total = 0
    unsupported = 0
    for finding in findings:
        for claim in finding.get("claims", []):
            total += 1
            evidence_id = claim.get("evidence_id")
            if not evidence_id:
                unsupported += 1
                issues.append(f"claim「{claim.get('label', '')}」缺少 evidence_id")
                continue
            item = evidence.get(evidence_id)
            if item is None:
                unsupported += 1
                issues.append(f"claim「{claim.get('label', '')}」引用了不存在的证据 {evidence_id}")
                continue
            source_value = _claim_value(item, claim.get("path", ""))
            if source_value is None:
                unsupported += 1
                issues.append(
                    f"claim「{claim.get('label', '')}」无法在证据 {evidence_id} 中定位 {claim.get('path', '')}"
                )
                continue
            if not _numeric_equal(claim.get("value"), source_value):
                unsupported += 1
                issues.append(
                    f"claim「{claim.get('label', '')}」数值 {claim.get('value')} 与证据值 {source_value} 不一致"
                )
    passed = unsupported == 0
    result = CheckResult(
        name="numeric_consistency",
        passed=passed,
        detail=f"核对 {total} 个数值 claim，{unsupported} 个无法复算" if total else "无数值 claim",
        issues=issues[:20],
    )
    return result, total, unsupported


def _check_metric_definition(evidence: EvidenceStore) -> CheckResult:
    issues: list[str] = []
    checked = 0
    for item in evidence.all():
        if not item.metric_id:
            continue
        checked += 1
        try:
            metric = get_metric(item.metric_id)
        except KeyError:
            issues.append(f"证据 {item.evidence_id} 引用了目录中不存在的指标 {item.metric_id}")
            continue
        definition = item.definition or {}
        if definition.get("metric_id") != metric.metric_id:
            issues.append(f"证据 {item.evidence_id} 的指标定义快照与目录不一致")
        if definition.get("formula") != metric.formula:
            issues.append(
                f"证据 {item.evidence_id} 的公式快照「{definition.get('formula')}」"
                f"与目录「{metric.formula}」不一致"
            )
        if item.sql and metric.source not in item.sql:
            issues.append(
                f"证据 {item.evidence_id} 的 SQL 未引用指标来源视图 {metric.source}"
            )
    return CheckResult(
        name="metric_definition",
        passed=not issues,
        detail=f"核对 {checked} 条指标的来源与口径",
        issues=issues[:20],
    )


def _check_time_window(plan: dict, data_start: str, data_end: str) -> CheckResult:
    issues: list[str] = []
    window = plan.get("window") or {}
    base_start = window.get("base_start")
    base_end = window.get("base_end")
    cur_start = window.get("current_start")
    cur_end = window.get("current_end")
    trend_start = window.get("trend_start")

    if not all([base_start, base_end, cur_start, cur_end]):
        return CheckResult(
            name="time_window",
            passed=False,
            detail="分析窗口不完整",
            issues=["缺少基期或当期窗口"],
        )

    if base_end >= cur_start:
        issues.append(f"基期结束 {base_end} 不早于当期开始 {cur_start}，窗口重叠")
    if cur_start > cur_end:
        issues.append(f"当期开始 {cur_start} 晚于当期结束 {cur_end}")
    for label, value in (
        ("基期开始", base_start),
        ("基期结束", base_end),
        ("当期开始", cur_start),
        ("当期结束", cur_end),
    ):
        if not (data_start <= value <= data_end):
            issues.append(f"{label} {value} 超出数据范围 {data_start} ~ {data_end}")
    if trend_start and trend_start > cur_end:
        issues.append(f"趋势起始 {trend_start} 晚于当期结束 {cur_end}")

    return CheckResult(
        name="time_window",
        passed=not issues,
        detail=(
            f"基期 {base_start}~{base_end}，当期 {cur_start}~{cur_end}"
            + (f"，趋势起点 {trend_start}" if trend_start else "")
        ),
        issues=issues,
    )


def _check_attribution_identity(evidence: EvidenceStore) -> CheckResult:
    issues: list[str] = []
    checked = 0
    for item in evidence.all():
        if item.tool_name != "attribute_risk_change":
            continue
        dimensions = item.data.get("dimensions") or {}
        for dim, payload in dimensions.items():
            records = payload.get("records") or []
            total_delta = payload.get("total_delta")
            if total_delta is None or not records:
                continue
            checked += 1
            effect_sum = sum(
                float(row.get("risk_effect", 0.0))
                + float(row.get("mix_effect", 0.0))
                + float(row.get("interaction", 0.0))
                for row in records
            )
            if abs(effect_sum - float(total_delta)) > 1e-8:
                issues.append(
                    f"证据 {item.evidence_id} 维度 {dim} 的效应之和 {effect_sum:.12f} "
                    f"不等于总体变化 {float(total_delta):.12f}"
                )
            if abs(float(total_delta)) > 1e-12:
                share_sum = sum(float(row.get("contribution_share", 0.0)) for row in records)
                if abs(share_sum - 1.0) > 1e-6:
                    issues.append(
                        f"证据 {item.evidence_id} 维度 {dim} 的贡献占比之和 {share_sum:.8f} 不等于 1"
                    )
    return CheckResult(
        name="attribution_identity",
        passed=not issues,
        detail=f"核对 {checked} 组归因恒等式" if checked else "无归因证据，跳过",
        issues=issues[:20],
    )


def _check_evidence_coverage(findings: list[dict], evidence: EvidenceStore) -> tuple[CheckResult, float]:
    required = [f for f in findings if f.get("kind") in ("verified_fact", "possible_cause")]
    if not required:
        return (
            CheckResult(name="evidence_coverage", passed=True, detail="无需证据的结论为 0 条"),
            1.0,
        )
    supported = 0
    issues: list[str] = []
    for finding in required:
        ids = finding.get("evidence_ids") or []
        if ids and all(evidence.get(evidence_id) is not None for evidence_id in ids):
            supported += 1
        else:
            issues.append(f"结论「{finding.get('text', '')[:40]}…」缺少有效证据")
    coverage = supported / len(required)
    return (
        CheckResult(
            name="evidence_coverage",
            passed=coverage >= 0.999,
            detail=f"{supported}/{len(required)} 条重要结论有证据支持（{coverage:.1%}）",
            issues=issues[:20],
        ),
        coverage,
    )


def validate_analysis(
    findings: list[dict],
    evidence: EvidenceStore,
    plan: dict,
    data_start: str,
    data_end: str,
) -> ValidationResult:
    numeric, total_claims, unsupported = _check_numeric(findings, evidence)
    definition = _check_metric_definition(evidence)
    time_window = _check_time_window(plan, data_start, data_end)
    identity = _check_attribution_identity(evidence)
    coverage_check, coverage = _check_evidence_coverage(findings, evidence)

    checks = [numeric, definition, time_window, identity, coverage_check]
    issues = [issue for check in checks for issue in check.issues]
    critical_failed = any(
        not check.passed for check in checks if check.name in CRITICAL_CHECKS
    )
    if critical_failed:
        status = "failed"
    elif coverage < 0.999:
        status = "partial"
    else:
        status = "verified"

    return ValidationResult(
        checks=checks,
        evidence_coverage=coverage,
        unsupported_claims=unsupported,
        total_claims=total_claims,
        status=status,
        issues=issues,
    )
