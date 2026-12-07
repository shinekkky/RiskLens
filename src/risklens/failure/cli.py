"""失败预测研究流水线的 CLI 入口。

三个子命令：

- ``collect``  采集带标签的训练数据（Trace + 故障注入）
- ``train``    训练并评估四种模型，输出 PR-AUC / 校准曲线 / 特征重要性
- ``intervene``  4.5 对照实验：四组策略的失败率、延迟与计算代价

用法::

    python -m risklens failure-study collect
    python -m risklens failure-study train
    python -m risklens failure-study intervene
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..config import REPORTS_DIR

PROCESSED_DIR = Path("data") / "processed"
DATASET_PATH = PROCESSED_DIR / "failure_dataset.csv"
TRACE_PATH = PROCESSED_DIR / "failure_trace.db"
MODEL_PATH = PROCESSED_DIR / "failure_model.json"


def _print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:  # pragma: no cover - Windows 控制台编码兜底
        print(text.encode("utf-8", errors="replace").decode("ascii", errors="replace"))


def run_study(action: str, args) -> int:
    if action == "collect":
        return _collect(args)
    if action == "train":
        return _train(args)
    if action == "intervene":
        return _intervene(args)
    _print(f"未知子命令：{action}")
    return 1


def _collect(args) -> int:
    from .collector import build_workload, collect, dataset_summary, write_dataset
    from .faults import ParamLevelInjector

    injector = ParamLevelInjector(rate=args.rate)
    result = collect(
        db_path=args.db,
        trace_db_path=args.trace_db,
        injector=injector,
        workload=build_workload(size=args.workload_size),
    )
    path = write_dataset(result.rows, args.dataset)
    summary = dataset_summary(result.rows)
    summary["dataset_path"] = str(path)
    summary["generated_at"] = datetime.now().isoformat(timespec="seconds")

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    (Path("data/processed") / "failure_dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _print("采集完成：")
    _print(f"  任务数        : {summary['tasks']}")
    _print(f"  样本数        : {summary['rows']}（每任务 {summary['steps_per_task']} 步）")
    _print(f"  步骤正样本率  : {summary['step_positive_rate']:.2%}")
    _print(f"  首次执行失败  : {summary['first_attempt_failed_tasks']} 个任务")
    _print(f"  最终任务失败  : {summary['final_task_failed_tasks']} 个任务")
    _print(f"  结果质量不合格: {summary['quality_failed_tasks']} 个任务")
    _print(f"  错误类型分布  : {summary['error_types']}")
    _print(f"  数据集        : {path}")
    return 0


def _train(args) -> int:
    from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
    from .modeling import (
        TARGET_FINAL,
        TARGET_FIRST_ATTEMPT,
        TARGET_STEP,
        baseline_results,
        cross_validate,
        feature_importance,
        leakage_report,
        load_dataset,
        save_model,
        train_final_model,
    )

    df = load_dataset(args.dataset)
    _print(f"载入数据集：{len(df)} 条样本 / {df['task_id'].nunique()} 个任务")

    report: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rows": len(df),
        "tasks": int(df["task_id"].nunique()),
    }
    leak = leakage_report(df, NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    report["leakage_check"] = leak
    _print(f"\n[泄漏检查] {'通过' if leak['leakage_safe'] else '未通过'}")
    for note in leak["notes"]:
        _print(f"  - {note}")

    for target, label in (
        (TARGET_STEP, "步骤级：本次执行是否失败"),
        (TARGET_FIRST_ATTEMPT, "任务级：首次执行是否失败"),
        (TARGET_FINAL, "任务级：最终任务是否失败"),
    ):
        if target not in df.columns:
            continue
        _print(f"\n=== 目标：{target}（{label}）===")
        results, extras = cross_validate(df, target=target, n_splits=args.folds)
        baselines = baseline_results(df, target=target)
        for name, result in {**baselines, **results}.items():
            _print(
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

    from .modeling import prepare_matrix

    model, encoder = train_final_model(df, target=args.target, model_name=args.model)
    # 导出时用真实样本自检：安全推理必须与原始模型一致，否则拒绝落盘
    sample_matrix = prepare_matrix(df, args.target)[0].head(200)
    save_model(
        model,
        encoder,
        args.model_out,
        threshold=args.threshold,
        target=args.target,
        sample_matrix=sample_matrix,
    )
    importances = feature_importance(model, encoder.feature_order)
    report["final_model"] = {
        "target": args.target,
        "model": args.model,
        "threshold": args.threshold,
        "feature_importance": importances[:20],
    }
    _print(f"\n最终模型：{args.model}（目标 {args.target}，阈值 {args.threshold}）")
    _print("  Top 特征：")
    for item in importances[:10]:
        _print(f"    {item['feature']:<30} {item['importance']:.4f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"failure_study_{stamp}.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    (REPORTS_DIR / "latest_failure_study.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    _print(f"\n报告：{path}")
    return 0


def _intervene(args) -> int:
    from .experiment import run_experiment

    _print(f"运行干预对照实验（{args.workload_size} 个任务 × 4 组策略）...")
    report = run_experiment(
        size=args.workload_size,
        db_path=args.db,
        trace_db_path=args.trace_db,
        model_path=args.model_out,
        threshold=args.threshold,
        rate=args.rate,
    )

    _print("\n=== 4.5 干预效果对照 ===")
    _print(
        f"{'策略':<15}{'最终失败率':>11}{'首次失败率':>11}"
        f"{'平均耗时ms':>11}{'延迟开销':>10}{'增强':>7}{'修复':>7}"
    )
    _print("-" * 74)
    for name, entry in report["results"].items():
        overhead = entry.get("latency_overhead_pct")
        overhead_text = f"+{overhead:.1f}%" if overhead is not None else "-"
        _print(
            f"{name:<15}"
            f"{entry['final_task_failure_rate']:>10.2%}"
            f"{entry['first_attempt_failure_rate']:>11.2%}"
            f"{entry['avg_latency_ms']:>11.1f}"
            f"{overhead_text:>10}"
            f"{entry['enhanced_count']:>7}"
            f"{entry['corrections']:>7}"
        )

    baseline = report["results"].get("no_predict")
    if baseline:
        _print("\n相对基线（no_predict）的收益：")
        for name, entry in report["results"].items():
            if name == "no_predict":
                continue
            _print(
                f"  {name:<15} 最终失败率 {baseline['final_task_failure_rate']:.2%} -> "
                f"{entry['final_task_failure_rate']:.2%}"
                f"（下降 {entry.get('failure_rate_reduction', 0):.2%}），"
                f"延迟开销 {entry.get('latency_overhead_pct', 0):.1f}%"
            )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"intervention_{stamp}.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    (REPORTS_DIR / "latest_intervention.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    _print(f"\n报告：{path}")
    return 0
