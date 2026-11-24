"""Answer Quality 评测：结论是否有证据支持、是否覆盖预期事实。"""
from __future__ import annotations

import time

from risklens.agent import RiskLensAgent
from risklens.tracing import TraceRecorder

from .common import case_result, category_result, check


def evaluate(cases: list[dict], planner_mode: str, data_start: str, data_end: str) -> dict:
    agent = RiskLensAgent(
        planner_mode=planner_mode,
        recorder=TraceRecorder(enabled=False),
    )
    results: list[dict] = []
    coverage_values: list[float] = []
    total_claims = 0
    unsupported_claims = 0
    latencies: list[float] = []
    completed = 0

    for case in cases:
        started = time.perf_counter()
        error = None
        try:
            result = agent.ask(case["question"], write_report=False)
        except Exception as exc:  # noqa: BLE001
            latency = (time.perf_counter() - started) * 1000
            results.append(
                case_result(
                    case,
                    passed=False,
                    score=0.0,
                    detail=f"{type(exc).__name__}: {exc}",
                    latency_ms=latency,
                    checks=[check("execution", False, str(exc))],
                )
            )
            continue
        latency = (time.perf_counter() - started) * 1000
        latencies.append(latency)

        validation = result.validation or {}
        coverage = float(validation.get("evidence_coverage", 0.0))
        unsupported = int(validation.get("unsupported_claims", 0))
        claims = int(validation.get("total_claims", 0))
        unsupported_rate = unsupported / claims if claims else 0.0
        coverage_values.append(coverage)
        total_claims += claims
        unsupported_claims += unsupported
        if result.status == "completed":
            completed += 1

        text = " ".join(item["text"] for item in result.findings)
        findings_kinds = {item["kind"] for item in result.findings}
        expected_status = case.get("expected_status", "completed")
        expected_task = case.get("expected_task_type")

        checks = [
            check("status", result.status == expected_status, f"期望 {expected_status}，实际 {result.status}"),
            check(
                "evidence_coverage",
                coverage >= float(case.get("min_evidence_coverage", 1.0)),
                f"{coverage:.1%}",
            ),
            check(
                "unsupported_claim_rate",
                unsupported_rate <= float(case.get("max_unsupported_rate", 0.0)),
                f"{unsupported_rate:.1%}（{unsupported}/{claims}）",
            ),
        ]
        if expected_task:
            checks.append(
                check(
                    "task_type",
                    result.plan.get("task_type") == expected_task,
                    f"期望 {expected_task}，实际 {result.plan.get('task_type')}",
                )
            )
        missing_keywords = [word for word in case.get("keywords", []) if word not in text]
        checks.append(check("keywords", not missing_keywords, f"缺少 {missing_keywords}"))
        missing_kinds = [kind for kind in case.get("kinds_include", []) if kind not in findings_kinds]
        checks.append(check("finding_kinds", not missing_kinds, f"缺少 {missing_kinds}"))

        passed = all(item["passed"] for item in checks)
        results.append(
            case_result(
                case,
                passed=passed,
                score=sum(1 for item in checks if item["passed"]) / len(checks),
                detail=error or ("结论与证据一致" if passed else "结论质量未达预期"),
                expected={
                    "status": expected_status,
                    "task_type": expected_task,
                    "keywords": case.get("keywords", []),
                },
                actual={
                    "status": result.status,
                    "task_type": result.plan.get("task_type"),
                    "evidence_coverage": coverage,
                    "unsupported_claims": unsupported,
                    "total_claims": claims,
                    "finding_kinds": sorted(findings_kinds),
                },
                latency_ms=latency,
                checks=checks,
            )
        )

    mean_coverage = sum(coverage_values) / len(coverage_values) if coverage_values else 0.0
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0
    unsupported_rate = unsupported_claims / total_claims if total_claims else 0.0
    task_success_rate = completed / len(cases) if cases else 0.0
    return category_result(
        "answer_quality",
        results,
        task_success_rate=task_success_rate,
        avg_evidence_coverage=mean_coverage,
        unsupported_claim_rate=unsupported_rate,
        avg_latency_ms=mean_latency,
        total_claims=total_claims,
        unsupported_claims=unsupported_claims,
    )
