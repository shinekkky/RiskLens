"""RiskLens Agent Evaluation：Planning / Tool Selection / SQL / Recovery / Answer Quality。

与单元测试的区别：
- 单元测试验证代码正确性；
- 本评测验证 Agent 行为（规划、工具选择、失败恢复、结论证据）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from risklens.config import (  # noqa: E402
    DATA_END_MONTH,
    DATA_MONTHS,
    EVALUATION_RESULTS_PATH,
    REPORTS_DIR,
)
from risklens.utils import shift_month  # noqa: E402

from evaluation.evaluators import answer_quality, planning, recovery, sql_accuracy, tool_selection  # noqa: E402
from evaluation.evaluators.common import load_cases  # noqa: E402

DATASET_VERSION = "1.0"

CATEGORIES = (
    ("planning", "planning_cases.json", planning.evaluate),
    ("tool_selection", "tool_selection_cases.json", tool_selection.evaluate),
    ("sql", "sql_cases.json", sql_accuracy.evaluate),
    ("recovery", "recovery_cases.json", recovery.evaluate),
    ("answer_quality", "answer_cases.json", answer_quality.evaluate),
)


def _summary(categories: dict) -> dict:
    answer = categories["answer_quality"]
    tool = categories["tool_selection"]
    return {
        "task_success_rate": answer.get("task_success_rate", 0.0),
        "planning_accuracy": categories["planning"]["accuracy"],
        "tool_selection_accuracy": tool["accuracy"],
        "tool_selection_mean_f1": tool.get("mean_f1", 0.0),
        "sql_execution_accuracy": categories["sql"]["accuracy"],
        "recovery_success_rate": categories["recovery"]["accuracy"],
        "evidence_coverage": answer.get("avg_evidence_coverage", 0.0),
        "unsupported_claim_rate": answer.get("unsupported_claim_rate", 0.0),
        "average_latency_ms": answer.get("avg_latency_ms", 0.0),
        "total_claims": answer.get("total_claims", 0),
        "unsupported_claims": answer.get("unsupported_claims", 0),
    }


def _render_markdown(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# RiskLens Agent Evaluation",
        "",
        f"> 生成时间：{report['generated_at']} ｜ Planner：{report['planner']} ｜ 数据集版本：{report['dataset_version']}",
        f"> 数据窗口：{report['data_start']} ~ {report['data_end']}",
        "",
        "## 一、总体指标",
        "",
        "| 指标 | 结果 |",
        "| --- | --- |",
        f"| Task Success Rate | {summary['task_success_rate']:.1%} |",
        f"| Planning Accuracy | {summary['planning_accuracy']:.1%} |",
        f"| Tool Selection Accuracy | {summary['tool_selection_accuracy']:.1%}（mean F1 {summary['tool_selection_mean_f1']:.3f}） |",
        f"| SQL Execution Accuracy | {summary['sql_execution_accuracy']:.1%} |",
        f"| Recovery Success Rate | {summary['recovery_success_rate']:.1%} |",
        f"| Evidence Coverage | {summary['evidence_coverage']:.1%} |",
        f"| Unsupported Claim Rate | {summary['unsupported_claim_rate']:.1%} |",
        f"| Average Latency | {summary['average_latency_ms']:.0f}ms |",
        "",
        "## 二、分类结果",
        "",
        "| 类别 | 通过 / 总数 | 准确率 |",
        "| --- | --- | --- |",
    ]
    labels = {
        "planning": "Planning",
        "tool_selection": "Tool Selection",
        "sql": "SQL",
        "recovery": "Recovery",
        "answer_quality": "Answer Quality",
    }
    for key, label in labels.items():
        item = report["categories"][key]
        lines.append(f"| {label} | {item['passed']} / {item['total']} | {item['accuracy']:.1%} |")

    lines.extend(["", "## 三、失败用例", ""])
    failures = [
        (key, case)
        for key, item in report["categories"].items()
        for case in item["cases"]
        if not case["passed"]
    ]
    if not failures:
        lines.append("_本次评测无失败用例。_")
    else:
        lines.append("| 类别 | 用例 | 问题 | 说明 | 实际结果 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for key, case in failures:
            actual = json.dumps(case.get("actual"), ensure_ascii=False, default=str)
            if len(actual) > 160:
                actual = actual[:157] + "..."
            lines.append(
                f"| {labels.get(key, key)} | {case['id']} | {case['question']} | "
                f"{case['detail']} | `{actual}` |"
            )

    lines.extend(
        [
            "",
            "## 四、评测说明",
            "",
            "- 本评测与 `tests/` 下的代码正确性单元测试分开：前者看 Agent 行为，后者看函数与 SQL 安全。",
            "- 数据由固定随机种子生成；Planner 固定为规则模式时可复现。",
            "- Answer Quality 不依赖 LLM 自评：证据覆盖率与可复算 claim 由独立 Python 校验器计算。",
            "- 评测保留每条用例的实际结果，而不仅仅展示总通过率。",
            "",
        ]
    )
    return "\n".join(lines)


def run_all(
    limit: int | None = None,
    planner: str = "rules",
    verbose: bool = True,
) -> dict:
    started = time.perf_counter()
    data_end = DATA_END_MONTH
    data_start = shift_month(data_end, -(DATA_MONTHS - 1))
    categories: dict[str, dict] = {}

    for key, dataset, evaluator in CATEGORIES:
        cases = load_cases(dataset)
        if limit:
            cases = cases[:limit]
        result = evaluator(cases, planner, data_start, data_end)
        categories[key] = result
        if verbose:
            print(
                f"[{key:<15}] {result['passed']:>2}/{result['total']:<2} "
                f"accuracy={result['accuracy']:.1%}"
            )
            for case in result["cases"]:
                if not case["passed"]:
                    print(f"   ✗ {case['id']}: {case['detail']}")

    summary = _summary(categories)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report = {
        "generated_at": generated_at,
        "planner": planner,
        "dataset_version": DATASET_VERSION,
        "data_start": data_start,
        "data_end": data_end,
        "limit": limit,
        "summary": {key: round(float(value), 4) for key, value in summary.items()},
        "categories": categories,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORTS_DIR / f"evaluation_{stamp}.json"
    md_path = REPORTS_DIR / f"evaluation_{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    EVALUATION_RESULTS_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    (REPORTS_DIR / "latest_evaluation.md").write_text(_render_markdown(report), encoding="utf-8")
    report["summary_path"] = str(json_path)
    report["markdown_path"] = str(md_path)

    if verbose:
        print("\n总体指标：")
        for key, value in report["summary"].items():
            if key.endswith("_rate") or key.endswith("_accuracy") or key.endswith("_coverage"):
                print(f"  {key:<28} {value:.1%}")
            elif key == "average_latency_ms":
                print(f"  {key:<28} {value:.0f}ms")
            else:
                print(f"  {key:<28} {value}")
        print(f"\n评测报告：{md_path}")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RiskLens Agent Evaluation")
    parser.add_argument("--limit", type=int, default=None, help="每个类别的用例上限")
    parser.add_argument("--planner", choices=["auto", "rules", "llm"], default="rules")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    run_all(limit=args.limit, planner=args.planner, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
