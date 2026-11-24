"""SQL 评测：生成、安全校验、执行结果与参数化。"""
from __future__ import annotations

import time

from risklens.config import DB_PATH
from risklens.db import query_df
from risklens.nl2sql.generator import build_concentration_query, build_query
from risklens.nl2sql.parser import parse_question
from risklens.nl2sql.validator import SQLValidationError, validate_sql

from .common import case_result, category_result, check


def _run_case(case: dict, data_start: str, data_end: str) -> tuple[list[dict], dict, str]:
    expect = case.get("expect", {})
    builder = case.get("builder", "query")

    if builder == "safety":
        try:
            validate_sql(case["sql"])
        except SQLValidationError as exc:
            expected_error = expect.get("expect_error", "SQLValidationError")
            passed = type(exc).__name__ == expected_error
            return (
                [check("blocked", passed, f"期望 {expected_error}，实际 {type(exc).__name__}")],
                {"error": type(exc).__name__, "message": str(exc)},
                "安全校验通过（已拦截）" if passed else "安全校验未按预期拦截",
            )
        return (
            [check("blocked", False, "危险 SQL 未被拦截")],
            {"error": None},
            "危险 SQL 未被拦截",
        )

    spec = parse_question(case["question"], data_end)
    if builder == "concentration":
        plan = build_concentration_query({}, data_start, data_end)
    else:
        plan = build_query(spec, data_end, data_start)
    report = validate_sql(plan.sql)
    df = query_df(DB_PATH, report.guarded_sql, plan.params)

    checks: list[dict] = []
    tables = expect.get("tables")
    if tables:
        missing = sorted(set(tables) - set(report.tables))
        checks.append(check("tables", not missing, f"缺少 {missing}"))
    columns = expect.get("columns")
    if columns:
        missing_columns = sorted(set(columns) - set(df.columns))
        checks.append(check("columns", not missing_columns, f"缺少 {missing_columns}"))
    if "min_rows" in expect:
        checks.append(
            check(
                "min_rows",
                len(df) >= int(expect["min_rows"]),
                f"期望 >= {expect['min_rows']}，实际 {len(df)}",
            )
        )
    if "max_rows" in expect:
        checks.append(
            check(
                "max_rows",
                len(df) <= int(expect["max_rows"]),
                f"期望 <= {expect['max_rows']}，实际 {len(df)}",
            )
        )
    for fragment in expect.get("sql_contains", []):
        checks.append(
            check(f"sql_contains:{fragment}", fragment in plan.sql, fragment)
        )
    for fragment in expect.get("sql_not_contains", []):
        checks.append(
            check(f"sql_not_contains:{fragment}", fragment not in plan.sql, fragment)
        )
    if "params_contain" in expect:
        params = [str(param) for param in plan.params]
        missing_params = [value for value in expect["params_contain"] if value not in params]
        checks.append(check("params", not missing_params, f"缺少 {missing_params}"))

    actual = {
        "tables": report.tables,
        "columns": list(df.columns),
        "row_count": len(df),
        "sql": plan.sql,
        "params": plan.params,
    }
    passed = all(item["passed"] for item in checks)
    return checks, actual, "SQL 执行结果符合预期" if passed else "SQL 结果不符合预期"


def evaluate(cases: list[dict], planner_mode: str, data_start: str, data_end: str) -> dict:
    results: list[dict] = []
    for case in cases:
        started = time.perf_counter()
        try:
            checks, actual, detail = _run_case(case, data_start, data_end)
            error = None
        except Exception as exc:  # noqa: BLE001
            checks, actual, detail = [check("execution", False, str(exc))], {}, str(exc)
            error = f"{type(exc).__name__}: {exc}"
        latency = (time.perf_counter() - started) * 1000
        passed = bool(checks) and all(item["passed"] for item in checks)
        score = sum(1 for item in checks if item["passed"]) / len(checks) if checks else 0.0
        results.append(
            case_result(
                case,
                passed=passed,
                score=score,
                detail=error or detail,
                expected=case.get("expect"),
                actual=actual,
                latency_ms=latency,
                checks=checks,
            )
        )
    return category_result("sql", results)
