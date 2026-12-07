"""4.5 干预效果评估：四组策略的对照实验。

对照的四种策略
--------------
============  ==========================================================
策略          说明
============  ==========================================================
no_predict    不使用风险预测：所有任务走常规 SQL 校验与执行
rules         使用固定规则：命中规则的任务走强化校验
model         使用 ML 风险预测：模型概率超阈值走强化校验
model_dynamic 风险预测 + 动态验证：除模型门控外，再按预测类型定制校验
============  ==========================================================

评估指标
--------
- **失败率**：首次执行失败率、最终任务失败率（核心收益指标）
- **延迟代价**：端到端耗时增量
- **计算代价**：额外探针次数（执行前验证要跑 SQL）
- **干预收益**：高风险任务被拦下且修正的比例

关键设计
--------
四个策略跑**同一批工作负载、同一套故障注入**（按确定性哈希固定），
因此失败率差异只能归因于干预策略本身。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from ..agent.executor import AgentExecutor
from ..agent.planner import RuleBasedPlanner
from ..config import DB_PATH
from ..tracing import TraceRecorder
from .collector import _run_with_hook, build_workload
from .faults import ParamLevelInjector
from .intervention import (
    ACTION_ENHANCED,
    ACTION_NORMAL,
    EnhancedValidator,
    ModelRiskGate,
    RiskDecision,
    RuleRiskGate,
)

STRATEGIES = ("no_predict", "rules", "model", "model_dynamic")


@dataclass
class StrategyResult:
    """一种策略下的运行结果。"""

    strategy: str
    tasks: int = 0
    first_attempt_failures: int = 0
    final_task_failures: int = 0
    quality_failures: int = 0
    total_latency_ms: float = 0.0
    probe_count: int = 0
    precheck_count: int = 0
    enhanced_count: int = 0
    gate_count: int = 0
    corrections: int = 0
    error_types: dict = field(default_factory=dict)

    @property
    def first_attempt_failure_rate(self) -> float:
        return self.first_attempt_failures / self.tasks if self.tasks else 0.0

    @property
    def final_task_failure_rate(self) -> float:
        return self.final_task_failures / self.tasks if self.tasks else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.tasks if self.tasks else 0.0

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "tasks": self.tasks,
            "first_attempt_failures": self.first_attempt_failures,
            "first_attempt_failure_rate": round(self.first_attempt_failure_rate, 6),
            "final_task_failures": self.final_task_failures,
            "final_task_failure_rate": round(self.final_task_failure_rate, 6),
            "quality_failures": self.quality_failures,
            "total_latency_ms": round(self.total_latency_ms, 3),
            "avg_latency_ms": round(self.avg_latency_ms, 3),
            "probe_count": self.probe_count,
            "precheck_count": self.precheck_count,
            "enhanced_count": self.enhanced_count,
            "gate_count": self.gate_count,
            "corrections": self.corrections,
            "error_types": dict(self.error_types),
        }


class _NoPredictGate:
    """不使用风险预测：恒定走常规路径。"""

    source = "no_predict"

    def decide(self, features: dict) -> RiskDecision:
        return RiskDecision(
            action=ACTION_NORMAL,
            risk_score=0.0,
            threshold=0.0,
            reason="未启用风险预测",
            source=self.source,
        )


class _DynamicGate:
    """风险预测 + 动态验证：模型概率决定**校验强度**。

    与 `model` 策略的区别不只是文案：`model` 对所有高风险任务一律执行完整校验，
    而动态验证按置信度分档——

    - 置信度低：只做静态 Schema / 参数检查（零额外查询）；
    - 置信度中：加上存在性探针（一条 COUNT 查询）；
    - 置信度高：完整校验（探针 + SQL 预检 + 参数修复 + 降级）。

    代价是"低置信度但确实有问题"的任务可能漏过；收益是同等失败率下
    探针与预检的次数更少、延迟更低。两种策略的取舍正是 4.5 要对比的。
    """

    source = "model_dynamic"

    def __init__(self, model_gate: ModelRiskGate):
        self.model_gate = model_gate
        self.last_score = 0.0

    def decide(self, features: dict) -> RiskDecision:
        decision = self.model_gate.decide(features)
        self.last_score = decision.risk_score
        if decision.action != ACTION_ENHANCED:
            return decision
        score = decision.risk_score
        if score >= 0.8:
            intensity = EnhancedValidator.INTENSITY_FULL
            reason = f"{decision.reason}；高置信风险，执行完整增强校验（Schema + 探针 + SQL 预检 + 修复）"
        elif score >= 0.5:
            intensity = EnhancedValidator.INTENSITY_MEDIUM
            reason = f"{decision.reason}；中置信风险，执行 Schema 检查与存在性探针"
        else:
            intensity = EnhancedValidator.INTENSITY_LIGHT
            reason = f"{decision.reason}；低置信风险，仅执行轻量 Schema 检查"
        return RiskDecision(
            action=ACTION_ENHANCED,
            risk_score=score,
            threshold=decision.threshold,
            reason=reason,
            source=self.source,
            intensity=intensity,
        )


def build_gate(strategy: str, model_path: Path | None = None, threshold: float = 0.5):
    """按策略名构造风险门控。"""
    if strategy == "no_predict":
        return _NoPredictGate()
    if strategy == "rules":
        return RuleRiskGate()
    if strategy == "model":
        if model_path is None:
            raise ValueError("model 策略需要模型路径")
        return ModelRiskGate.from_file(model_path, threshold=threshold)
    if strategy == "model_dynamic":
        if model_path is None:
            raise ValueError("model_dynamic 策略需要模型路径")
        return _DynamicGate(ModelRiskGate.from_file(model_path, threshold=threshold))
    raise ValueError(f"未知策略：{strategy}")


def run_strategy(
    strategy: str,
    questions: list[str],
    *,
    db_path: Path | str = DB_PATH,
    trace_db_path: Path | str = "data/processed/intervention_trace.db",
    injector: ParamLevelInjector | None = None,
    model_path: Path | None = None,
    threshold: float = 0.5,
    write_report: bool = False,
) -> StrategyResult:
    """在给定策略下跑完整批工作负载。"""
    injector = injector or ParamLevelInjector()
    gate = build_gate(strategy, model_path, threshold)
    validator = EnhancedValidator(db_path)

    result = StrategyResult(strategy=strategy)
    recorder = TraceRecorder(trace_db_path)
    try:
        for question in questions:
            executor = AgentExecutor(
                db_path=db_path,
                recorder=recorder,
                planner=RuleBasedPlanner(),
                risk_gate=gate,
                validator=validator,
            )
            from .collector import _FaultHook

            hook = _FaultHook(injector, question)
            started = time.perf_counter()
            outcome = _run_with_hook(executor, question, hook, write_report)
            elapsed = (time.perf_counter() - started) * 1000

            result.tasks += 1
            result.total_latency_ms += elapsed
            for step in outcome.trace:
                step_type = step.get("step_type")
                if step_type == "risk_gate":
                    result.gate_count += 1
                    if step.get("input", {}).get("action") == ACTION_ENHANCED:
                        result.enhanced_count += 1
                elif step_type == "precheck":
                    result.precheck_count += 1
                    result.probe_count += int(
                        (step.get("input") or {}).get("defects") is not None
                    )
                    result.corrections += 1

            from .labels import build_task_labels

            labels = build_task_labels(
                {"task_id": outcome.task_id, "status": outcome.status},
                outcome.trace,
                validation=outcome.validation,
            )
            if labels.first_attempt_failed:
                result.first_attempt_failures += 1
            if labels.final_task_failed:
                result.final_task_failures += 1
            if labels.quality_failed:
                result.quality_failures += 1
            for item in labels.step_labels:
                if item["step_failed"] and item["step_error_type"]:
                    key = item["step_error_type"]
                    result.error_types[key] = result.error_types.get(key, 0) + 1
    finally:
        recorder.close()

    return result


def run_experiment(
    *,
    strategies: tuple[str, ...] = STRATEGIES,
    size: int = 120,
    db_path: Path | str = DB_PATH,
    trace_db_path: Path | str = "data/processed/intervention_trace.db",
    model_path: Path | None = None,
    threshold: float = 0.5,
    rate: float = 0.18,
) -> dict:
    """跑完整对照实验，返回各策略结果与相对基线的收益。"""
    questions = build_workload(size=size)
    results: dict[str, StrategyResult] = {}

    for strategy in strategies:
        # 每个策略使用独立的 Trace 库，但注入由问题文本决定，四组完全一致
        trace_path = Path(str(trace_db_path)).with_name(
            f"{Path(trace_db_path).stem}_{strategy}.db"
        )
        results[strategy] = run_strategy(
            strategy,
            questions,
            db_path=db_path,
            trace_db_path=trace_path,
            injector=ParamLevelInjector(rate=rate),
            model_path=model_path,
            threshold=threshold,
        )

    baseline = results.get("no_predict")
    comparison: dict = {}
    for name, result in results.items():
        entry = result.to_dict()
        if baseline is not None and name != "no_predict":
            entry["failure_rate_reduction"] = round(
                baseline.final_task_failure_rate - result.final_task_failure_rate, 6
            )
            entry["first_attempt_reduction"] = round(
                baseline.first_attempt_failure_rate - result.first_attempt_failure_rate, 6
            )
            entry["latency_overhead_ms"] = round(
                result.avg_latency_ms - baseline.avg_latency_ms, 3
            )
            entry["latency_overhead_pct"] = round(
                (
                    (result.avg_latency_ms - baseline.avg_latency_ms)
                    / baseline.avg_latency_ms
                    * 100
                    if baseline.avg_latency_ms
                    else 0.0
                ),
                3,
            )
            entry["extra_probes"] = result.probe_count - baseline.probe_count
        comparison[name] = entry

    return {
        "workload_size": len(questions),
        "threshold": threshold,
        "inject_rate": rate,
        "results": comparison,
    }
