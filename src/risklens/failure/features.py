"""4.2 特征工程：任务 / 数据库 / 执行 / Agent 四类特征。

决策时点约束（4.1 的注意事项）
------------------------------
特征分为两类，装配时严格区分：

``STATIC``  —— 计划完成后即可观测，与执行结果无关；
``DYNAMIC`` —— 截至当前步为止**已经发生**的事（历史步的耗时、错误、重试）。

任何「当前步自己的」执行耗时 / 错误类型 / 返回行数都不得进入特征，
否则就是把标签倒灌进输入。因此本模块的 :class:`RiskContext` 只接受
「当前步之前」的状态，执行结果由标签层单独计算。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..semantic.catalog import METRICS
from ..semantic.schema import TABLES
from .preview import SqlStructure, planned_sql, sql_structure

# ---------------------------------------------------------------------------
# 特征分组
# ---------------------------------------------------------------------------
NUMERIC_FEATURES: list[str] = [
    # --- 任务特征 ---
    "sql_length",
    "join_count",
    "filter_count",
    "select_count",
    "aggregate_count",
    "case_when_count",
    "subquery_count",
    "has_group_by",
    "has_order_by",
    "has_limit",
    "param_count",
    "n_dimensions",
    "n_filters",
    "window_months",
    "n_required_tools",
    "question_length",
    "task_complexity_score",
    "sql_complexity_score",
    # --- 数据库特征 ---
    "schema_table_count",
    "schema_column_count",
    "schema_view_count",
    "schema_complexity",
    "metric_dimension_count",
    "metric_is_python",
    # --- 执行特征（截至当前步之前）---
    "steps_done",
    "prior_error_count",
    "prior_retry_count",
    "prior_empty_count",
    "prior_timeout_count",
    "prior_sql_error_count",
    "step_index",
    # --- Agent 特征 ---
    "agent_tool_calls",
    "agent_path_length",
    "agent_recovery_used",
    "history_error_rate",
]

CATEGORICAL_FEATURES: list[str] = [
    "task_type",
    "metric_id",
    "tool_name",
    "planner",
    "metric_source",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

#: 严禁进入预测特征的字段（事后结果）。数据集构建阶段会断言这一点。
FORBIDDEN_FEATURES: frozenset[str] = frozenset(
    {
        "step_failed",
        "step_error_type",
        "step_latency_ms",
        "step_row_count",
        "task_failed",
        "task_status",
        "final_task_failed",
        "quality_failed",
        "first_attempt_failed",
    }
)

#: 墙钟时间类特征：受机器负载影响、跨环境不可比，且往往是执行顺序的代理。
#: 即使它在决策时点可观测，也不适合作为预测特征。
WALL_CLOCK_FEATURES: frozenset[str] = frozenset(
    {
        "elapsed_ms_before",
        "step_latency_ms",
    }
)

#: 历史错误类型（用于 DYNAMIC 计数）
ERROR_TYPES: tuple[str, ...] = (
    "metric_not_found",
    "empty_data",
    "schema_mismatch",
    "permission_denied",
    "unsupported_operation",
    "timeout",
    "query_error",
    "tool_failure",
    "sql_syntax",
    "budget_exceeded",
    "validation_failed",
)


# ---------------------------------------------------------------------------
# 数据库 / Schema 特征
# ---------------------------------------------------------------------------
def schema_complexity() -> dict:
    """从语义层注册表计算 Schema 复杂度特征。

    这是**静态**特征：注册表在任务开始前即已确定。
    """
    tables = list(TABLES.values())
    total_columns = sum(len(t.columns) for t in tables)
    view_count = sum(1 for t in tables if t.name.startswith("v_"))
    base_count = len(tables) - view_count
    avg_columns = total_columns / len(tables) if tables else 0.0
    pii_columns = sum(1 for t in tables for c in t.columns if c.pii)

    # 复杂度评分：表数量、字段数量、视图层数与平均字段数的加权组合
    complexity = (
        0.30 * min(len(tables) / 20.0, 1.0)
        + 0.30 * min(total_columns / 200.0, 1.0)
        + 0.20 * min(view_count / 10.0, 1.0)
        + 0.20 * min(avg_columns / 20.0, 1.0)
    )
    return {
        "schema_table_count": float(len(tables)),
        "schema_column_count": float(total_columns),
        "schema_view_count": float(view_count),
        "schema_complexity": round(complexity, 6),
        "schema_base_table_count": float(base_count),
        "schema_avg_columns": round(avg_columns, 4),
        "schema_pii_column_count": float(pii_columns),
    }


# ---------------------------------------------------------------------------
# 决策时上下文
# ---------------------------------------------------------------------------
@dataclass
class PriorStep:
    """当前步**之前**已完成的一步的摘要。"""

    tool_name: str = ""
    status: str = "success"
    error_type: str = ""
    latency_ms: float = 0.0
    row_count: int = 0
    attempt: int = 1
    recovered: bool = False


@dataclass
class RiskContext:
    """构造特征所需的、在决策时点可观测的全部信息。"""

    # --- 静态：计划 ---
    task_type: str = ""
    metric_id: str = ""
    planner: str = ""
    question: str = ""
    dimensions: list[str] = field(default_factory=list)
    filters: dict = field(default_factory=dict)
    window_months: int = 0
    required_tools: list[str] = field(default_factory=list)
    tool_name: str = ""
    arguments: dict = field(default_factory=dict)
    data_start: str = ""
    data_end: str = ""

    # --- 动态：截至当前步之前 ---
    prior_steps: list[PriorStep] = field(default_factory=list)
    step_index: int = 0
    elapsed_ms_before: float = 0.0
    agent_tool_calls: int = 0
    agent_recovery_used: bool = False
    history_error_rate: float = 0.0

    def to_dict(self) -> dict:
        return {
            "task_type": self.task_type,
            "metric_id": self.metric_id,
            "planner": self.planner,
            "tool_name": self.tool_name,
            "step_index": self.step_index,
            "prior_steps": len(self.prior_steps),
            "agent_tool_calls": self.agent_tool_calls,
        }


# ---------------------------------------------------------------------------
# 特征装配
# ---------------------------------------------------------------------------
def _task_complexity(
    dimensions: list[str],
    filters: dict,
    window_months: int,
    required_tools: list[str],
    structure: SqlStructure,
) -> float:
    """任务复杂度评分。

    维度越多、过滤越组合、时间窗越长、要跑的链路越长，任务越难完成。
    取值范围约 [0, 1]。
    """
    score = (
        0.25 * min(len(dimensions) / 3.0, 1.0)
        + 0.20 * min(len(filters) / 3.0, 1.0)
        + 0.20 * min(max(window_months, 0) / 24.0, 1.0)
        + 0.20 * min(len(required_tools) / 8.0, 1.0)
        + 0.15 * min(structure.sql_length / 600.0, 1.0)
    )
    return round(min(score, 1.0), 6)


def _sql_complexity(structure: SqlStructure) -> float:
    """SQL 结构复杂度评分：聚合、嵌套、分组排序都会放大出错概率。"""
    if not structure.has_sql:
        return 0.0
    score = (
        0.25 * min(structure.aggregate_count / 6.0, 1.0)
        + 0.20 * min(structure.subquery_count / 2.0, 1.0)
        + 0.20 * min(structure.case_when_count / 4.0, 1.0)
        + 0.15 * min(structure.filter_count / 6.0, 1.0)
        + 0.10 * float(structure.has_group_by)
        + 0.10 * float(structure.has_order_by)
    )
    return round(min(score, 1.0), 6)


def _agent_path_length(prior_steps: list[PriorStep], required_tools: list[str]) -> float:
    """Agent 执行路径长度：已经走过的步数 + 剩余规划步数。"""
    executed = len(prior_steps)
    remaining = max(len(required_tools) - executed, 0)
    return float(executed + remaining)


def build_features(ctx: RiskContext) -> dict:
    """装配单个决策点的特征向量。

    只使用 :class:`RiskContext` 中的信息 —— 这些在**执行当前步之前**均可观测。
    """
    structure = sql_structure(
        planned_sql(
            ctx.tool_name,
            ctx.arguments,
            data_start=ctx.data_start,
            data_end=ctx.data_end,
        )
    )
    schema = schema_complexity()
    metric = METRICS.get(ctx.metric_id)

    prior = ctx.prior_steps
    prior_errors = [s for s in prior if s.status != "success"]
    prior_error_types = [s.error_type for s in prior_errors]

    features: dict = {
        # --- 任务特征 ---
        "sql_length": float(structure.sql_length),
        "join_count": float(structure.join_count),
        "filter_count": float(structure.filter_count),
        "select_count": float(structure.select_count),
        "aggregate_count": float(structure.aggregate_count),
        "case_when_count": float(structure.case_when_count),
        "subquery_count": float(structure.subquery_count),
        "has_group_by": float(structure.has_group_by),
        "has_order_by": float(structure.has_order_by),
        "has_limit": float(structure.has_limit),
        "param_count": float(structure.param_count),
        "n_dimensions": float(len(ctx.dimensions)),
        "n_filters": float(len(ctx.filters)),
        "window_months": float(ctx.window_months),
        "n_required_tools": float(len(ctx.required_tools)),
        "question_length": float(len(ctx.question or "")),
        "task_complexity_score": _task_complexity(
            ctx.dimensions, ctx.filters, ctx.window_months, ctx.required_tools, structure
        ),
        "sql_complexity_score": _sql_complexity(structure),
        # --- 数据库特征 ---
        "schema_table_count": schema["schema_table_count"],
        "schema_column_count": schema["schema_column_count"],
        "schema_view_count": schema["schema_view_count"],
        "schema_complexity": schema["schema_complexity"],
        "metric_dimension_count": float(len(metric.dimensions) if metric else 0.0),
        "metric_is_python": float(metric.computation == "python") if metric else 0.0,
        # --- 执行特征（历史步）---
        "steps_done": float(len(prior)),
        "prior_error_count": float(len(prior_errors)),
        "prior_retry_count": float(sum(1 for s in prior if s.attempt > 1)),
        "prior_empty_count": float(prior_error_types.count("empty_data")),
        "prior_timeout_count": float(prior_error_types.count("timeout")),
        "prior_sql_error_count": float(
            sum(
                1
                for t in prior_error_types
                if t in ("sql_syntax", "query_error", "schema_mismatch")
            )
        ),
        "step_index": float(ctx.step_index),
        # --- Agent 特征 ---
        "agent_tool_calls": float(ctx.agent_tool_calls),
        "agent_path_length": _agent_path_length(prior, ctx.required_tools),
        "agent_recovery_used": float(ctx.agent_recovery_used),
        "history_error_rate": float(ctx.history_error_rate),
        # --- 类别特征 ---
        "task_type": ctx.task_type or "unknown",
        "metric_id": ctx.metric_id or "unknown",
        "tool_name": ctx.tool_name or "unknown",
        "planner": ctx.planner or "unknown",
        "metric_source": metric.source if metric else "unknown",
    }
    return features


def assert_no_leakage(feature_names: list[str]) -> None:
    """确保特征集合不含事后结果字段与墙钟时间字段。"""
    overlap = sorted(set(feature_names) & FORBIDDEN_FEATURES)
    if overlap:
        raise ValueError(f"特征集合包含事后结果字段，构成标签泄漏：{overlap}")
    clock = sorted(set(feature_names) & WALL_CLOCK_FEATURES)
    if clock:
        raise ValueError(
            f"特征集合包含墙钟时间字段，跨环境不可比且易成为执行顺序的代理：{clock}"
        )
