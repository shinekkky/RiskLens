"""评测用例加载与统一结果结构。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"


def load_cases(name: str) -> list[dict]:
    path = DATASETS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def case_result(
    case: dict,
    *,
    passed: bool,
    score: float,
    detail: str,
    expected: Any = None,
    actual: Any = None,
    latency_ms: float = 0.0,
    checks: Optional[list[dict]] = None,
) -> dict:
    return {
        "id": case.get("id", "?"),
        "question": case.get("question", ""),
        "passed": bool(passed),
        "score": round(float(score), 4),
        "detail": detail,
        "expected": expected,
        "actual": actual,
        "latency_ms": round(float(latency_ms), 2),
        "checks": checks or [],
    }


def category_result(category: str, cases: list[dict], **metrics: float) -> dict:
    passed = sum(1 for case in cases if case["passed"])
    total = len(cases)
    result = {
        "category": category,
        "passed": passed,
        "total": total,
        "accuracy": passed / total if total else 0.0,
        "cases": cases,
    }
    result.update({key: round(float(value), 4) for key, value in metrics.items()})
    return result


def check(name: str, ok: bool, detail: str = "") -> dict:
    return {"name": name, "passed": bool(ok), "detail": detail}
