"""数据采集：批量跑 Agent，产出带标签的训练样本。

采集流程
--------
1. 用 :func:`build_workload` 生成覆盖不同复杂度的问题；
2. 对每个问题跑一遍 Agent，注入由任务属性决定的故障制造正样本；
3. 从每次运行的 ``risk_decisions``（决策时点特征）与执行结果配对，
   得到「特征 -> 标签」样本；
4. 落盘为 CSV，供 4.4 的模型训练使用。

样本粒度
--------
样本单位是**一次工具执行尝试**（step），不是整个任务。这样：
- 标签可直接由该次执行的成功/失败得到；
- 同一任务内可以有多条样本，反映 Agent 执行路径上的风险波动；
- 任务级标签（首次执行失败 / 最终任务失败 / 结果质量不合格）随样本携带，
  用于任务级分组划分与聚合评估。
"""
from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..agent.executor import AgentExecutor
from ..agent.planner import RuleBasedPlanner
from ..config import DB_PATH, TRACE_DB_PATH
from ..tracing import TraceRecorder
from .faults import ParamLevelInjector
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .labels import build_task_labels

# ---------------------------------------------------------------------------
# 工作负载生成
# ---------------------------------------------------------------------------
#: 指标 -> 中文别名（用于拼装问题）
_METRIC_ALIASES: dict[str, str] = {
    "overdue_rate": "逾期率",
    "overdue_loan_rate": "逾期贷款率",
    "m1_plus_rate": "M1+ 逾期率",
    "m3_plus_rate": "M3+ 不良率",
    "npl_rate": "不良率",
    "write_off_rate": "核销率",
    "net_loss_rate": "净损失率",
    "collection_rate": "回款率",
    "recovery_rate": "客户回收率",
    "new_customer_ratio": "新客放款占比",
    "risk_adjusted_return": "风险调整收益",
    "loan_amount": "放款金额",
    "loan_count": "贷款笔数",
    "balance_outstanding": "在贷余额",
    "expected_loss": "预期损失",
    "industry_hhi": "行业集中度 HHI",
    "industry_cr3": "行业 CR3",
}

#: 过滤取值
_REGIONS = ("华东", "华南", "华北", "华中", "西部")
_INDUSTRIES = ("制造业", "批发零售", "住宿餐饮", "交通运输", "信息技术", "房地产建筑")
_CUSTOMER_TYPES = ("新客", "老客", "复贷")
_CHANNELS = ("线上", "线下", "合作渠道")
_RATINGS = ("A", "B", "C", "D")

#: 归因类问题覆盖的维度组合
_DIMENSION_SETS: tuple[tuple[str, ...], ...] = (
    ("industry",),
    ("customer_type",),
    ("region",),
    ("industry", "customer_type"),
    ("region", "customer_type"),
    ("industry", "customer_type", "customer_cohort"),
    ("region", "industry", "customer_type"),
)


def _filter_clause(index: int) -> str:
    """按索引确定性地挑一个过滤条件。"""
    choice = index % 5
    if choice == 0:
        return f"{_REGIONS[index % len(_REGIONS)]}地区"
    if choice == 1:
        return f"{_INDUSTRIES[index % len(_INDUSTRIES)]}行业"
    if choice == 2:
        return f"{_CUSTOMER_TYPES[index % len(_CUSTOMER_TYPES)]}"
    if choice == 3:
        return f"{_CHANNELS[index % len(_CHANNELS)]}渠道"
    return f"{_RATINGS[index % len(_RATINGS)]}级"


def _window_clause(index: int) -> str:
    """按索引确定性地挑一个时间窗口。"""
    choice = index % 6
    if choice == 0:
        return "最近三个月"
    if choice == 1:
        return "最近六个月"
    if choice == 2:
        return "最近一年"
    if choice == 3:
        return "最近两年"
    if choice == 4:
        return "最近二十四个月"
    return "最近十二个月"


def build_workload(size: int = 240) -> list[str]:
    """生成覆盖不同复杂度的问题列表。

    组合维度：指标 × 过滤条件 × 时间窗口 × 问题模板 × 维度集合，
    保证特征的取值范围足够宽（否则模型只能学到常数）。
    """
    metric_ids = list(_METRIC_ALIASES)
    questions: list[str] = []
    seen: set[str] = set()

    index = 0
    while len(questions) < size and index < size * 12:
        metric_id = metric_ids[index % len(metric_ids)]
        alias = _METRIC_ALIASES[metric_id]
        filter_clause = _filter_clause(index)
        window = _window_clause(index)
        dims = _DIMENSION_SETS[(index // 3) % len(_DIMENSION_SETS)]
        template = index % 8

        if template == 0:
            question = f"{filter_clause}{window}{alias}是多少？"
        elif template == 1:
            question = f"{filter_clause}{window}{alias}趋势如何？"
        elif template == 2:
            question = f"各{dims[0]}{window}{alias}排名TOP5"
        elif template == 3:
            question = f"{filter_clause}{window}{alias}按{'和'.join(dims[:2])}拆解"
        elif template == 4:
            question = f"{window}{alias}在{filter_clause}为什么上升？"
        elif template == 5:
            question = f"按{dims[0]}对比{filter_clause}{window}{alias}"
        elif template == 6:
            question = f"{filter_clause}{window}{alias}异常诊断"
        else:
            question = f"{window}综合诊断：{filter_clause}{alias}为什么上升？"

        if question not in seen:
            seen.add(question)
            questions.append(question)
        index += 1

    return questions


@dataclass
class CollectionResult:
    """一次采集的产出。"""

    rows: list[dict]
    task_count: int
    step_count: int
    positive_steps: int

    @property
    def positive_rate(self) -> float:
        return self.positive_steps / self.step_count if self.step_count else 0.0


class _FaultHook:
    """参数层故障注入：改坏参数，让工具自然报错。

    为什么改参数而不是抛异常
    ------------------------
    抛异常的注入发生在工具边界，**执行前校验看不到**：预检已经跑完了，
    异常才出现，于是动态干预对这类故障无能为力，实验只能得出"零收益"。
    这不是模型的问题，而是干预点选错了。

    改参数则不同：缺陷真实存在于参数里，工具会自然报错，而执行前的
    Schema 检查 / 参数校验 / 存在性探针**能够提前发现并修复**。
    这正是 4.5 要验证的机制。

    注入只发生在**首个执行 SQL 的工具**的**第一次尝试**上：
    - 打在 metadata 工具上会让失败显得像"计划阶段出错"；
    - 打在每一次尝试上会让故障不可恢复，抹平"首次失败但重试救回"的样本。
    """

    def __init__(self, injector: ParamLevelInjector, task_id: str):
        self.injector = injector
        self.task_id = task_id
        self._fired = False
        self.data_start = ""
        self.data_end = ""

    def __call__(self, tool_name: str, arguments: dict) -> None:
        if self._fired:
            return
        fault_class = self.injector.plan(
            self.task_id, tool_name, attempt=1, arguments=arguments
        )
        if fault_class is None:
            return
        self._fired = True
        corrupted = self.injector.corrupt(
            fault_class,
            tool_name,
            arguments,
            data_start=self.data_start,
            data_end=self.data_end,
        )
        # 原地改写：工具随后拿到的就是被改坏的参数
        arguments.clear()
        arguments.update(corrupted)


def _make_error(error_type: str, message: str):
    """构造能被 ``classify_exception`` 正确分类的异常。

    用于**执行层**故障注入（超时等资源耗尽类问题）。参数层故障不走这里：
    那类缺陷必须真实存在于参数里，执行前校验才能发现并修复。
    """
    from ..db import DatabaseError
    from ..nl2sql.validator import SQLValidationError
    from ..tools.base import (
        EmptyDataError,
        MetricNotFoundError,
        UnsupportedOperationError,
    )

    if error_type == "permission_denied":
        return SQLValidationError(message)
    if error_type == "empty_data":
        return EmptyDataError(message)
    if error_type == "metric_not_found":
        return MetricNotFoundError(message)
    if error_type == "unsupported_operation":
        return UnsupportedOperationError(message)
    if error_type == "timeout":
        return TimeoutError(message)
    return DatabaseError(message)


def collect(
    db_path: Path | str = DB_PATH,
    trace_db_path: Path | str = TRACE_DB_PATH,
    *,
    injector: ParamLevelInjector | None = None,
    workload: Iterable[str] | None = None,
    write_report: bool = False,
) -> CollectionResult:
    """跑一遍工作负载并产出训练样本。"""
    injector = injector or ParamLevelInjector()
    questions = list(workload if workload is not None else build_workload())

    rows: list[dict] = []
    task_count = 0
    step_count = 0
    positive_steps = 0

    # 共用一个 TraceRecorder：逐任务开关连接既慢又会打断事务
    recorder = TraceRecorder(trace_db_path)
    try:
        for question in questions:
            # task_id 在 Trace 落库时生成；用问题本身做注入键，保证可复现
            hook = _FaultHook(injector, question)
            executor = AgentExecutor(
                db_path=db_path,
                recorder=recorder,
                # 采集固定用规则 Planner：LLM Planner 会引入网络延迟与不确定性，
                # 训练数据必须可复现（同一工作负载重跑得到同样的样本）。
                planner=RuleBasedPlanner(),
                risk_gate=_CollectGate(),
            )
            result = _run_with_hook(executor, question, hook, write_report)

            task_count += 1
            task_rows = _rows_from_result(result, question)
            rows.extend(task_rows)
            step_count += len(task_rows)
            positive_steps += sum(1 for r in task_rows if r["step_failed"])
    finally:
        recorder.close()

    return CollectionResult(
        rows=rows,
        task_count=task_count,
        step_count=step_count,
        positive_steps=positive_steps,
    )


class _CollectGate:
    """采集用门控：只记录特征与决策点，不改变执行行为。"""

    source = "collector"

    def decide(self, features: dict):
        from .intervention import ACTION_NORMAL, RiskDecision

        return RiskDecision(
            action=ACTION_NORMAL,
            risk_score=0.0,
            threshold=0.0,
            reason="采集模式：仅记录决策时点特征",
            source=self.source,
        )


def _run_with_hook(executor: AgentExecutor, question: str, hook, write_report: bool):
    """执行任务并把故障钩子注入到 ToolContext。"""
    from ..tools import ToolContext

    original_init = ToolContext.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.fault_hook = hook
        # 钩子需要数据范围来构造越界窗口
        hook.data_start = self.data_start
        hook.data_end = self.data_end

    ToolContext.__init__ = patched_init
    try:
        return executor.run(question, write_report=write_report)
    finally:
        ToolContext.__init__ = original_init


def _rows_from_result(result, question: str) -> list[dict]:
    """把一次运行拆成 step 级训练样本。"""
    labels = build_task_labels(
        {
            "task_id": result.task_id,
            "status": result.status,
        },
        result.trace,
        validation=result.validation,
    )
    step_label_map = {
        item["step_id"]: item for item in labels.step_labels
    }

    rows: list[dict] = []
    # 决策快照按 seq 排序；工具执行步骤携带 _decision_seq，可精确配对
    decisions = {d["seq"]: d for d in result.risk_decisions}
    for step in result.trace:
        if step.get("step_type") != "tool":
            continue
        seq = (step.get("input") or {}).get("_decision_seq")
        decision = decisions.get(seq)
        if decision is None:
            continue
        features = dict(decision["features"])

        label = step_label_map.get(step.get("step_id"), {})
        row = {
            "task_id": result.task_id,
            "step_id": step.get("step_id"),
            "question": question,
            "step_index": decision["features"].get("step_index", 0),
            "tool_name": step.get("tool_name") or "",
            "step_status": step.get("status") or "",
            "step_error_type": label.get("step_error_type", ""),
            "step_latency_ms": float(step.get("latency_ms") or 0.0),
            "step_failed": int(label.get("step_failed", 0)),
            "first_attempt_failed": int(labels.first_attempt_failed),
            "final_task_failed": int(labels.final_task_failed),
            "quality_failed": int(labels.quality_failed),
            "task_status": result.status,
            "retry_count": labels.retry_count,
            "recovery_used": int(labels.recovery_used),
            "validation_status": labels.validation_status,
        }
        row.update(features)
        rows.append(row)

    return rows


DATASET_COLUMNS: list[str] = (
    ["task_id", "step_id", "question", "step_index", "tool_name"]
    + NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
    + [
        "step_status",
        "step_error_type",
        "step_latency_ms",
        "step_failed",
        "first_attempt_failed",
        "final_task_failed",
        "quality_failed",
        "task_status",
        "retry_count",
        "recovery_used",
        "validation_status",
    ]
)


def write_dataset(rows: list[dict], path: Path | str) -> Path:
    """写出训练数据集 CSV。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [c for c in DATASET_COLUMNS if any(c in row for row in rows)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})
    return path


def dataset_summary(rows: list[dict]) -> dict:
    """数据集摘要：正样本率、任务数、标签分布。"""
    if not rows:
        return {"rows": 0}
    tasks = {row["task_id"] for row in rows}
    summary = {
        "rows": len(rows),
        "tasks": len(tasks),
        "steps_per_task": round(len(rows) / len(tasks), 2),
        "step_failed": sum(int(row.get("step_failed") or 0) for row in rows),
        "step_positive_rate": round(
            sum(int(row.get("step_failed") or 0) for row in rows) / len(rows), 6
        ),
        "first_attempt_failed_tasks": sum(
            1 for task in tasks
            if any(int(r.get("first_attempt_failed") or 0) for r in rows if r["task_id"] == task)
        ),
        "final_task_failed_tasks": sum(
            1 for task in tasks
            if any(int(r.get("final_task_failed") or 0) for r in rows if r["task_id"] == task)
        ),
        "quality_failed_tasks": sum(
            1 for task in tasks
            if any(int(r.get("quality_failed") or 0) for r in rows if r["task_id"] == task)
        ),
        "error_types": {},
        "tool_distribution": {},
    }
    for row in rows:
        error_type = str(row.get("step_error_type") or "")
        if error_type:
            summary["error_types"][error_type] = summary["error_types"].get(error_type, 0) + 1
        tool = str(row.get("tool_name") or "")
        summary["tool_distribution"][tool] = summary["tool_distribution"].get(tool, 0) + 1
    return summary
