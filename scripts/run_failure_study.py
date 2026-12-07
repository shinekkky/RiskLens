"""失败预测研究：采集数据 -> 训练模型 -> 评估。

用法（在项目根目录执行）::

    python scripts/run_failure_study.py collect      # 采集训练数据
    python scripts/run_failure_study.py train        # 训练并评估
    python scripts/run_failure_study.py all          # 采集 + 训练 + 评估

产物落在 ``data/processed/`` 与 ``reports/``。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risklens.config import DB_PATH
from risklens.failure.collector import (
    build_workload,
    collect,
    dataset_summary,
    write_dataset,
)
from risklens.failure.faults import ParamLevelInjector
from risklens.failure.modeling import (
    TARGET_FINAL,
    TARGET_FIRST_ATTEMPT,
    TARGET_STEP,
    baseline_results,
    cross_validate,
    feature_importance,
    leakage_report,
    load_dataset,
    prepare_matrix,
    save_model,
    train_final_model,
)

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
DATASET_PATH = PROCESSED / "failure_dataset.csv"
STUDY_TRACE_PATH = PROCESSED / "failure_trace.db"
MODEL_PATH = PROCESSED / "failure_model.json"


def cmd_collect(args: argparse.Namespace) -> int:
    print("采集失败预测训练数据 ...")
    injector = ParamLevelInjector(rate=args.rate)
    result = collect(
        db_path=args.db,
        trace_db_path=args.trace_db,
        injector=injector,
        workload=build_workload(size=args.workload_size),
    )
    path = write_dataset(result.rows, args.output)
    summary = dataset_summary(result.rows)
    summary["dataset_path"] = str(path)
    summary["trace_db"] = str(args.trace_db)
    summary["workload_size"] = args.workload_size
    summary["injector"] = injector.to_dict()
    summary["generated_at"] = datetime.now().isoformat(timespec="seconds")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "failure_dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"  任务数     : {summary['tasks']}")
    print(f"  样本数     : {summary['rows']}（每任务 {summary['steps_per_task']} 步）")
    print(f"  步骤正样本率: {summary['step_positive_rate']:.2%}")
    print(f"  首次执行失败任务: {summary['first_attempt_failed_tasks']}")
    print(f"  最终任务失败任务: {summary['final_task_failed_tasks']}")
    print(f"  结果质量不合格任务: {summary['quality_failed_tasks']}")
    print(f"  错误类型分布: {summary['error_types']}")
    print(f"  数据集: {path}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    df = load_dataset(args.dataset)
    print(f"载入数据集：{len(df)} 条样本 / {df['task_id'].nunique()} 个任务")

    report: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(args.dataset),
        "rows": len(df),
        "tasks": int(df["task_id"].nunique()),
    }

    # --- 泄漏检查 ---
    from risklens.failure.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    leak = leakage_report(df, feature_columns)
    report["leakage_check"] = leak
    print(f"\n[泄漏检查] {'通过' if leak['leakage_safe'] else '未通过'}：{leak['notes'][0]}")

    # --- 三个标签分别评估 ---
    for target, label in (
        (TARGET_STEP, "步骤级：本次执行是否失败"),
        (TARGET_FIRST_ATTEMPT, "任务级：首次执行是否失败"),
        (TARGET_FINAL, "任务级：最终任务是否失败"),
    ):
        if target not in df.columns:
            continue
        print(f"\n=== 目标：{target}（{label}）===")
        results, extras = cross_validate(df, target=target, n_splits=args.folds)
        baselines = baseline_results(df, target=target)

        for name, result in {**baselines, **results}.items():
            print(
                f"  {name:<22} PR-AUC={result.pr_auc:.4f}  "
                f"Recall={result.recall:.4f}  Precision={result.precision:.4f}  "
                f"F1={result.f1:.4f}  Brier={result.brier:.4f}"
            )
        report.setdefault("models", {})[target] = {
            name: result.to_dict() for name, result in {**baselines, **results}.items()
        }
        report.setdefault("oof", {})[target] = {
            name: [float(v) for v in prob] for name, prob in extras["oof"].items()
        }
        report.setdefault("y_true", {})[target] = [int(v) for v in extras["y"]]

    # --- 训练最终模型（供 4.5 门控使用） ---
    target = args.target
    model, encoder = train_final_model(df, target=target, model_name=args.model)
    # 导出时用真实样本自检：安全推理必须与原始模型一致，否则拒绝落盘
    sample_matrix = prepare_matrix(df, target)[0].head(200)
    save_model(
        model,
        encoder,
        args.model_out,
        threshold=args.threshold,
        target=target,
        sample_matrix=sample_matrix,
    )
    feature_order = encoder.feature_order
    importances = feature_importance(model, feature_order)
    report["final_model"] = {
        "target": target,
        "model": args.model,
        "threshold": args.threshold,
        "path": str(args.model_out),
        "feature_importance": importances[:20],
    }
    print(f"\n最终模型：{args.model}（目标 {target}，阈值 {args.threshold}）-> {args.model_out}")
    print("  Top 特征：")
    for item in importances[:10]:
        print(f"    {item['feature']:<28} {item['importance']:.4f}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS / f"failure_study_{stamp}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    (REPORTS / "latest_failure_study.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"\n报告：{report_path}")
    return 0


def cmd_intervene(args: argparse.Namespace) -> int:
    """4.5 对照实验：四种策略的失败率 / 延迟 / 计算代价。"""
    from risklens.failure.experiment import run_experiment

    print(f"运行干预对照实验（{args.workload_size} 个任务 × 4 组策略）...")
    report = run_experiment(
        size=args.workload_size,
        db_path=args.db,
        trace_db_path=args.trace_db,
        model_path=args.model_out,
        threshold=args.threshold,
        rate=args.rate,
    )

    print("\n=== 4.5 干预效果对照 ===")
    header = (
        f"{'策略':<14}{'最终失败率':>10}{'首次失败率':>10}"
        f"{'平均耗时ms':>11}{'延迟开销':>10}{'增强次数':>9}{'探针数':>8}"
    )
    print(header)
    print("-" * 72)
    baseline = report["results"].get("no_predict")
    for name, entry in report["results"].items():
        overhead = entry.get("latency_overhead_pct")
        overhead_text = f"+{overhead:.1f}%" if overhead is not None else "-"
        print(
            f"{name:<14}"
            f"{entry['final_task_failure_rate']:>9.2%}"
            f"{entry['first_attempt_failure_rate']:>10.2%}"
            f"{entry['avg_latency_ms']:>11.1f}"
            f"{overhead_text:>10}"
            f"{entry['enhanced_count']:>9}"
            f"{entry.get('extra_probes', entry['precheck_count']):>8}"
        )

    if baseline:
        print("\n相对基线（no_predict）的收益：")
        for name, entry in report["results"].items():
            if name == "no_predict":
                continue
            reduction = entry.get("failure_rate_reduction", 0.0)
            print(
                f"  {name:<14} 最终失败率下降 {reduction:.2%}"
                f"（{baseline['final_task_failure_rate']:.2%} -> "
                f"{entry['final_task_failure_rate']:.2%}），"
                f"延迟开销 {entry.get('latency_overhead_pct', 0):.1f}%"
            )

    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = REPORTS / f"intervention_{stamp}.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    (REPORTS / "latest_intervention.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"\n报告：{path}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    cmd_collect(args)
    print()
    cmd_train(args)
    print()
    return cmd_intervene(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="失败预测研究流水线")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--db", type=Path, default=DB_PATH, help="分析库路径")
        p.add_argument("--trace-db", type=Path, default=STUDY_TRACE_PATH, help="Trace 库路径")
        p.add_argument("--dataset", type=Path, default=DATASET_PATH, help="数据集路径")
        p.add_argument("--model-out", type=Path, default=MODEL_PATH, help="模型输出路径")
        p.add_argument("--rate", type=float, default=0.18, help="基础注入概率（失败率随任务复杂度上升）")
        p.add_argument("--workload-size", type=int, default=240, help="工作负载问题数量")
        p.add_argument("--model", default="lightgbm", help="最终模型类型")
        p.add_argument("--target", default=TARGET_STEP, help="最终模型的训练目标")
        p.add_argument("--threshold", type=float, default=0.5, help="门控阈值")
        p.add_argument("--folds", type=int, default=5, help="交叉验证折数")

    p_collect = sub.add_parser("collect", help="采集训练数据")
    add_common(p_collect)
    p_collect.add_argument("--output", type=Path, default=DATASET_PATH, help="数据集输出路径")
    p_collect.set_defaults(func=cmd_collect)

    p_train = sub.add_parser("train", help="训练并评估模型")
    add_common(p_train)
    p_train.set_defaults(func=cmd_train)

    p_all = sub.add_parser("all", help="采集 + 训练 + 干预对照")
    add_common(p_all)
    p_all.add_argument("--output", type=Path, default=DATASET_PATH, help="数据集输出路径")
    p_all.set_defaults(func=cmd_all)

    p_intervene = sub.add_parser("intervene", help="4.5 干预效果对照实验")
    add_common(p_intervene)
    p_intervene.set_defaults(func=cmd_intervene)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
