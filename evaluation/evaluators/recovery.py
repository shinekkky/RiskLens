"""Recovery 评测：错误类型 -> 恢复动作是否符合策略。"""
from __future__ import annotations

import time

from risklens.agent.recovery import RecoveryManager

from .common import case_result, category_result, check


def evaluate(cases: list[dict], planner_mode: str, data_start: str, data_end: str) -> dict:
    manager = RecoveryManager()
    results: list[dict] = []

    for case in cases:
        started = time.perf_counter()
        arguments = dict(case.get("arguments") or {})
        decision = manager.decide(
            error_type=case["error_type"],
            tool_name=case.get("tool_name", ""),
            attempt=int(case.get("attempt", 1)),
            arguments=arguments,
            message=case.get("error_type", ""),
        )
        latency = (time.perf_counter() - started) * 1000

        checks = [
            check(
                "action",
                decision.action == case["expected_action"],
                f"期望 {case['expected_action']}，实际 {decision.action}",
            )
        ]
        if case.get("expected_start_changed") and arguments.get("start"):
            modified_start = decision.modified_arguments.get("start")
            checks.append(
                check(
                    "window_shrunk",
                    modified_start is not None and modified_start != arguments["start"],
                    f"原窗口起点 {arguments['start']}，重试起点 {modified_start}",
                )
            )
        if decision.action == "stop":
            checks.append(check("no_retry", True, "不可重试错误已停止"))

        passed = all(item["passed"] for item in checks)
        results.append(
            case_result(
                case,
                passed=passed,
                score=sum(1 for item in checks if item["passed"]) / len(checks),
                detail=decision.reason,
                expected={"action": case["expected_action"]},
                actual={
                    "action": decision.action,
                    "reason": decision.reason,
                    "modified_arguments": decision.modified_arguments,
                },
                latency_ms=latency,
                checks=checks,
            )
        )

    return category_result("recovery", results)
