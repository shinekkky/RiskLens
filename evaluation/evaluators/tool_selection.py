"""Tool Selection 评测：Planner 是否选择了正确的工具集合。"""
from __future__ import annotations

import time

from risklens.agent.planner import Planner

from .common import case_result, category_result, check


def evaluate(cases: list[dict], planner_mode: str, data_start: str, data_end: str) -> dict:
    planner = Planner(mode=planner_mode)
    results: list[dict] = []
    f1_scores: list[float] = []

    for case in cases:
        expected = set(case.get("expected_tools", []))
        forbidden = set(case.get("forbidden_tools", []))
        started = time.perf_counter()
        error = None
        plan = None
        try:
            plan = planner.plan(case["question"], data_start, data_end)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        latency = (time.perf_counter() - started) * 1000

        planned = set(plan.required_tools) if plan else set()
        hit = expected & planned
        recall = len(hit) / len(expected) if expected else 1.0
        precision = len(hit) / len(planned) if planned else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_scores.append(f1)
        forbidden_hit = forbidden & planned

        checks = [
            check(
                "required_tools",
                expected.issubset(planned),
                f"缺少 {sorted(expected - planned)}",
            ),
            check(
                "forbidden_tools",
                not forbidden_hit,
                f"误选 {sorted(forbidden_hit)}",
            ),
        ]
        passed = all(item["passed"] for item in checks) and error is None
        results.append(
            case_result(
                case,
                passed=passed,
                score=f1,
                detail=error or ("工具选择正确" if passed else "工具选择不匹配"),
                expected=sorted(expected),
                actual=sorted(planned),
                latency_ms=latency,
                checks=checks,
            )
        )

    mean_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return category_result("tool_selection", results, mean_f1=mean_f1)
