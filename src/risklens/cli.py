"""RiskLens 命令行入口。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import RiskLensAgent
from .config import DB_PATH
from .semantic.catalog import CATEGORY_ORDER, metrics_by_category


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass


def _print_trace(result, limit: int = 20) -> None:
    trace = result.trace[:limit]
    print("\n" + "─" * 78)
    print(f"  执行轨迹（Task {result.task_id}，共 {len(result.trace)} 步）")
    print("─" * 78)
    for index, step in enumerate(trace, 1):
        step_type = step.get("step_type", "")
        tool = step.get("tool_name") or "-"
        print(
            f"  [{index:02d}] {step_type:<10} {tool:<22} "
            f"{step.get('status', ''):<8} {float(step.get('latency_ms', 0)):>7.1f}ms"
        )
        if step.get("output_summary"):
            print(f"       {step['output_summary']}")
        if step.get("error"):
            print(f"       ERROR: {step['error']}")
        sql = (step.get("input") or {}).get("_sql")
        if sql:
            first_line = sql.strip().splitlines()[0]
            print(f"       SQL: {first_line} ...")
    print("─" * 78)


def _print_result(result, show_trace: bool = True) -> None:
    print(f"\n任务：{result.task_id} ｜ 状态：{result.status} ｜ 规划器：{result.planner}")
    print(f"问题：{result.question}")
    if result.plan:
        print(
            f"计划：{result.plan.get('task_type')} ｜ 指标：{result.metric.get('metric_name')}"
            f" ｜ 窗口：{result.window.get('current_start')} ~ {result.window.get('current_end')}"
        )
    facts = [item for item in result.findings if item["kind"] == "verified_fact"]
    causes = [item for item in result.findings if item["kind"] == "possible_cause"]
    hypotheses = [item for item in result.findings if item["kind"] == "hypothesis"]
    actions = [item for item in result.findings if item["kind"] == "action"]

    if facts:
        print("\n已验证的数据事实：")
        for index, item in enumerate(facts, 1):
            ev = f"（{'、'.join(item['evidence_ids'])}）" if item["evidence_ids"] else ""
            print(f"  {index}. {item['text']}{ev}")
    if causes:
        print("\n基于数据的可能原因：")
        for index, item in enumerate(causes, 1):
            print(f"  {index}. {item['text']}")
    if hypotheses:
        print("\n需要进一步核实的业务假设：")
        for index, item in enumerate(hypotheses, 1):
            print(f"  {index}. {item['text']}")
    if actions:
        print("\n建议动作：")
        for index, item in enumerate(actions, 1):
            print(f"  {index}. {item['text']}")
    if result.validation:
        print(
            f"\n证据校验：{result.validation['status']} ｜ "
            f"覆盖率 {result.validation['evidence_coverage']:.1%} ｜ "
            f"无法复算 claim {result.validation['unsupported_claims']}/"
            f"{result.validation['total_claims']}"
        )
    if result.report_path:
        print(f"\n报告已生成：{result.report_path}")
    if show_trace:
        _print_trace(result)


def cmd_build_data(args) -> int:
    from .data.generate import generate_all

    summary = generate_all(n_loans=args.loans, seed=args.seed)
    print("数据生成完成：")
    for key, value in summary.items():
        print(f"  {key:<12} {value}")
    return 0


def cmd_ask(args) -> int:
    agent = RiskLensAgent(planner_mode=args.planner)
    result = agent.ask(args.question, write_report=not args.no_report)
    _print_result(result, show_trace=not args.quiet)
    if args.json:
        payload = {
            "task_id": result.task_id,
            "question": result.question,
            "status": result.status,
            "planner": result.planner,
            "plan": result.plan,
            "metric": result.metric,
            "window": result.window,
            "findings": result.findings,
            "recommendations": result.recommendations,
            "validation": result.validation,
            "report_path": str(result.report_path) if result.report_path else None,
            "trace": result.trace,
            "evidence_ids": [item["evidence_id"] for item in result.evidence],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0 if result.status in ("completed", "partial") else 1


def cmd_demo(args) -> int:
    questions = [
        "最近三个月逾期率是多少？",
        "最近一年 M3+ 不良率如何变化？",
        "哪个行业导致逾期率上升？",
        "哪些客户风险最高？",
        "华东地区最近三个月逾期率为什么上升？",
        "预期损失是多少？",
    ]
    agent = RiskLensAgent(planner_mode=args.planner)
    results = []
    for question in questions:
        print("\n" + "=" * 78)
        result = agent.ask(question, write_report=not args.no_report)
        _print_result(result, show_trace=False)
        results.append(result)
    print("\n" + "=" * 78)
    print(f"共执行 {len(results)} 个任务，报告目录：{agent.executor.reports_dir}")
    return 0 if all(item.status in ("completed", "partial") for item in results) else 1


def cmd_metrics(args) -> int:
    grouped = metrics_by_category()
    categories = [args.category] if args.category else CATEGORY_ORDER
    total = 0
    for category in categories:
        metrics = grouped.get(category, [])
        if not metrics:
            continue
        print(f"\n## {category}")
        print(f"{'指标 ID':<22} {'指标名称':<18} {'单位':<6} {'方向':<12} 支持维度")
        print("─" * 110)
        for metric in metrics:
            total += 1
            print(
                f"{metric.metric_id:<22} {metric.metric_name:<18} "
                f"{metric.unit or '-':<6} {metric.direction:<12} "
                f"{', '.join(metric.dimensions) or '组合级'}"
            )
            print(f"  口径：{metric.description}")
            if args.verbose:
                for caveat in metric.caveats:
                    print(f"  限制：{caveat}")
    print(f"\n共 {total} 个指标，定义于 src/risklens/semantic/catalog.py")
    return 0


def cmd_trace(args) -> int:
    from .tracing import TraceRecorder

    recorder = TraceRecorder()
    tasks = recorder.list_tasks(limit=args.limit)
    if not tasks:
        print("暂无执行记录。先运行 `python -m risklens demo` 或 `risklens ask ...`。")
        return 0
    print(f"{'Task':<10} {'状态':<10} {'类型':<26} {'规划器':<10} {'步数':<5} {'耗时':<9} 问题")
    print("─" * 130)
    for task in tasks:
        print(
            f"{task['task_id']:<10} {task['status']:<10} "
            f"{task['task_type']:<26} {task['planner']:<10} "
            f"{task['step_count']:<5} {task['total_latency_ms']:>7.1f}ms  {task['user_query']}"
        )
    print(f"\n共 {len(tasks)} 条任务；Trace 数据库：{recorder.storage.db_path if recorder.storage else '-'}")
    return 0


def cmd_trace_show(args) -> int:
    from .tracing import TraceRecorder

    recorder = TraceRecorder()
    task = recorder.get_task(args.task_id)
    if not task:
        print(f"未找到任务：{args.task_id}", file=sys.stderr)
        return 1
    print(f"Task {task['task_id']} ｜ {task['status']} ｜ {task['task_type']} ｜ 规划器 {task['planner']}")
    print(f"问题：{task['user_query']}")
    print(f"开始：{task['started_at']} ｜ 结束：{task['finished_at']} ｜ 耗时：{task['total_latency_ms']:.1f}ms")
    if task.get("plan"):
        print("计划：" + json.dumps(task["plan"], ensure_ascii=False))
    print("\n执行步骤：")
    for index, step in enumerate(task["steps"], 1):
        print(
            f"  [{index:02d}] {step['step_type']:<10} {step['tool_name'] or '-':<22} "
            f"{step['status']:<8} {step['latency_ms']:>7.1f}ms  {step['output_summary']}"
        )
        if step.get("error"):
            print(f"       ERROR: {step['error']}")
        sql = (step.get("input") or {}).get("_sql")
        if sql:
            print("       SQL:")
            for line in sql.strip().splitlines():
                print(f"         {line}")
    return 0


def cmd_eval(args) -> int:
    from .config import PROJECT_ROOT

    sys.path.insert(0, str(PROJECT_ROOT))
    from evaluation.run_eval import run_all

    report = run_all(limit=args.limit, planner=args.planner, verbose=not args.quiet)
    print(f"\n评测结果：{report.get('summary_path')}")
    return 0


def cmd_failure_study(args) -> int:
    """失败预测研究流水线（采集 / 训练 / 干预对照）。"""
    from .failure.cli import run_study

    return run_study(args.action, args)


def cmd_serve(args) -> int:
    from .web.server import serve

    serve(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="risklens",
        description="RiskLens：信贷风险分析智能体（指标语义层 + Planner + 工具 + 证据验证）",
    )
    parser.add_argument("--version", action="version", version="risklens 2.0.0")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-data", help="生成演示数据与 SQLite 数据库")
    p_build.add_argument("--loans", type=int, default=6000)
    p_build.add_argument("--seed", type=int, default=42)
    p_build.set_defaults(func=cmd_build_data)

    p_ask = sub.add_parser("ask", help="提出业务问题")
    p_ask.add_argument("question", help="自然语言业务问题")
    p_ask.add_argument("--planner", choices=["auto", "rules", "llm"], default="auto")
    p_ask.add_argument("--no-report", action="store_true", help="不落盘 Markdown 报告")
    p_ask.add_argument("--quiet", action="store_true", help="不打印执行轨迹")
    p_ask.add_argument("--json", action="store_true", help="额外输出 JSON")
    p_ask.set_defaults(func=cmd_ask)

    p_demo = sub.add_parser("demo", help="运行五类任务的演示问题集")
    p_demo.add_argument("--planner", choices=["auto", "rules", "llm"], default="auto")
    p_demo.add_argument("--no-report", action="store_true")
    p_demo.set_defaults(func=cmd_demo)

    p_metrics = sub.add_parser("metrics", help="列出指标目录")
    p_metrics.add_argument("--category", choices=list(CATEGORY_ORDER), default=None)
    p_metrics.add_argument("--verbose", action="store_true", help="显示口径限制")
    p_metrics.set_defaults(func=cmd_metrics)

    p_trace = sub.add_parser("trace", help="查看最近任务")
    p_trace.add_argument("--limit", type=int, default=20)
    p_trace.set_defaults(func=cmd_trace)

    p_trace_show = sub.add_parser("trace-show", help="回放单个任务")
    p_trace_show.add_argument("task_id")
    p_trace_show.set_defaults(func=cmd_trace_show)

    p_eval = sub.add_parser("eval", help="运行 Agent 行为评测")
    p_eval.add_argument("--limit", type=int, default=None, help="限制每个类别的用例数")
    p_eval.add_argument("--planner", choices=["auto", "rules", "llm"], default="rules")
    p_eval.add_argument("--quiet", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_serve = sub.add_parser("serve", help="启动本地 Web 界面")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=cmd_serve)

    p_failure = sub.add_parser(
        "failure-study",
        help="失败预测与风险感知干预研究（采集 / 训练 / 干预对照）",
    )
    p_failure.add_argument(
        "action",
        choices=["collect", "train", "intervene"],
        help="collect=采集训练数据，train=训练评估，intervene=干预对照实验",
    )
    p_failure.add_argument("--db", type=Path, default=DB_PATH, help="分析库路径")
    p_failure.add_argument("--trace-db", type=Path, default=Path("data/processed/failure_trace.db"))
    p_failure.add_argument("--dataset", type=Path, default=Path("data/processed/failure_dataset.csv"))
    p_failure.add_argument("--model-out", type=Path, default=Path("data/processed/failure_model.json"))
    p_failure.add_argument("--rate", type=float, default=0.18, help="基础故障注入概率")
    p_failure.add_argument("--workload-size", type=int, default=240, help="工作负载任务数")
    p_failure.add_argument("--model", default="lightgbm", help="最终模型类型")
    p_failure.add_argument("--target", default="step_failed", help="最终模型的训练目标")
    p_failure.add_argument("--threshold", type=float, default=0.5, help="门控阈值")
    p_failure.add_argument("--folds", type=int, default=5, help="交叉验证折数")
    p_failure.set_defaults(func=cmd_failure_study)

    return parser


def main(argv: list[str] | None = None) -> int:
    _setup_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("build-data",) or Path(DB_PATH).exists():
        return args.func(args)
    print(
        "未检测到演示数据库，请先运行：python -m risklens build-data",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
