"""Planning 评测：任务类型、指标、过滤条件与维度是否识别正确。"""
from __future__ import annotations

import time

from risklens.agent.planner import Planner

from .common import case_result, category_result, check


def evaluate(cases: list[dict], planner_mode: str, data_start: str, data_end: str) -> dict:
    planner = Planner(mode=planner_mode)
    results: list[dict] = []

    for case in cases:
        expected = case["expected"]
        started = time.perf_counter()
        error = None
        plan = None
        try:
            plan = planner.plan(case["question"], data_start, data_end)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        latency = (time.perf_counter() - started) * 1000

        checks = []
        actual: dict = {}
        if plan is not None:
            actual = plan.to_dict()
            checks.append(
                check(
                    "task_type",
                    plan.task_type == expected["task_type"],
                    f"期望 {expected['task_type']}，实际 {plan.task_type}",
                )
            )
            checks.append(
                check(
                    "metric_id",
                    plan.metric_id == expected["metric_id"],
                    f"期望 {expected['metric_id']}，实际 {plan.metric_id}",
                )
            )
            if "filters" in expected:
                checks.append(
                    check(
                        "filters",
                        all(plan.filters.get(key) == value for key, value in expected["filters"].items()),
                        f"期望包含 {expected['filters']}，实际 {plan.filters}",
                    )
                )
            if "dimensions_include" in expected:
                checks.append(
                    check(
                        "dimensions",
                        all(dim in plan.dimensions for dim in expected["dimensions_include"]),
                        f"期望包含 {expected['dimensions_include']}，实际 {plan.dimensions}",
                    )
                )
        else:
            checks.append(check("planning", False, error or "规划失败"))

        passed = bool(checks) and all(item["passed"] for item in checks)
        score = sum(1 for item in checks if item["passed"]) / len(checks) if checks else 0.0
        results.append(
            case_result(
                case,
                passed=passed,
                score=score,
                detail=error or ("规划通过" if passed else "规划字段不匹配"),
                expected=expected,
                actual=actual,
                latency_ms=latency,
                checks=checks,
            )
        )

    return category_result("planning", results)
