"""SQL 生成器：基于指标语义层与白名单模板拼装参数化 SQL。

原则：
- 指标公式来自可信的指标目录，不拼接用户输入；
- 维度/列名经过白名单校验；
- 过滤值一律使用 ? 参数绑定，杜绝 SQL 注入。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import DEFAULT_TOP_N
from ..semantic.catalog import METRICS, Metric
from ..utils import shift_month
from .parser import (
    INTENT_ANOMALY,
    INTENT_ATTRIBUTION,
    INTENT_COMPARE,
    INTENT_RANK,
    INTENT_TREND,
    QuerySpec,
)

# 支持“分子/分母”拆解的比率型指标
COMPONENTS: Dict[str, Tuple[str, str]] = {
    "overdue_rate": ("SUM(overdue_amount)", "SUM(due_amount)"),
    "overdue_loan_rate": (
        "SUM(CASE WHEN overdue_amount > 0 THEN 1 ELSE 0 END)",
        "COUNT(*)",
    ),
    "m1_plus_rate": (
        "SUM(CASE WHEN overdue_days >= 30 THEN balance ELSE 0 END)",
        "SUM(balance)",
    ),
    "m3_plus_rate": (
        "SUM(CASE WHEN overdue_days >= 90 THEN balance ELSE 0 END)",
        "SUM(balance)",
    ),
    "npl_rate": (
        "SUM(CASE WHEN risk_stage IN ('M3', 'M3+') THEN balance ELSE 0 END)",
        "SUM(balance)",
    ),
    "new_customer_ratio": (
        "SUM(CASE WHEN customer_type = '新客' THEN amount ELSE 0 END)",
        "SUM(amount)",
    ),
    "collection_rate": (
        "SUM(due_amount - overdue_amount)",
        "SUM(due_amount)",
    ),
    "write_off_rate": ("SUM(write_off_amount)", "SUM(balance)"),
    "net_loss_rate": (
        "SUM(write_off_amount - recovery_amount)",
        "SUM(balance)",
    ),
    "recovery_rate": ("SUM(recovery_amount)", "SUM(write_off_amount)"),
    "risk_adjusted_return": (
        "SUM(interest_income) - (SUM(write_off_amount) - SUM(recovery_amount))",
        "SUM(balance)",
    ),
}


class SQLGenerationError(RuntimeError):
    pass


@dataclass
class SQLPlan:
    sql: str
    params: List
    metric: Metric
    start: str
    end: str
    title: str = ""
    grain: str = "month"

    def to_dict(self) -> dict:
        return {
            "sql": self.sql,
            "params": self.params,
            "metric": self.metric.metric_id,
            "start": self.start,
            "end": self.end,
            "title": self.title,
            "grain": self.grain,
        }


def resolve_window(spec: QuerySpec, end_month: str, data_start: str) -> Tuple[str, str]:
    if spec.start_month and spec.end_month:
        start = max(spec.start_month, data_start)
        end = min(spec.end_month, end_month)
        return start, end
    months = max(1, spec.months)
    start = max(shift_month(end_month, -(months - 1)), data_start)
    return start, end_month


def _where(metric: Metric, filters: Dict[str, str], start: str, end: str) -> Tuple[List[str], List]:
    clauses = [f"{metric.time_expr} BETWEEN ? AND ?"]
    params: List = [start, end]
    for column, value in filters.items():
        if column not in metric.dimensions:
            raise SQLGenerationError(f"指标「{metric.metric_name}」不支持过滤维度：{column}")
        clauses.append(f"{column} = ?")
        params.append(value)
    return clauses, params


def _select_group(dims: Sequence[str]) -> str:
    return ", ".join(f"{d} AS {d}" for d in dims)


def build_metric_query(
    metric_id: str,
    filters: Dict[str, str],
    start: str,
    end: str,
    dimensions: Sequence[str] = (),
    mode: str = "scalar",
    limit: Optional[int] = None,
) -> SQLPlan:
    """构建通用指标查询。

    mode:
      - scalar: 单值
      - group:  按维度分组
      - trend:  按月（及可选维度）分组
    """
    metric = METRICS[metric_id]
    if metric.computation == "python":
        raise SQLGenerationError(f"指标 {metric_id} 由 Python 计算，不能直接生成 SQL")
    if not metric.formula_sql and metric_id not in COMPONENTS:
        raise SQLGenerationError(f"指标 {metric_id} 缺少可执行公式")
    where, params = _where(metric, filters, start, end)
    where_sql = " AND ".join(where)

    if mode == "trend":
        groups = [f"{metric.time_expr} AS period", *[f"{d} AS {d}" for d in dimensions]]
        select = ", ".join(groups + [f"ROUND({metric.formula_sql}, 8) AS value"])
        group_by = ", ".join(str(i + 1) for i in range(len(groups)))
        order = "period" + "".join(f", {d}" for d in dimensions)
        sql = (
            f"SELECT {select}\nFROM {metric.source}\nWHERE {where_sql}\n"
            f"GROUP BY {group_by}\nORDER BY {order}"
        )
        return SQLPlan(sql, params, metric, start, end, f"{metric.metric_name}趋势", "month")

    if mode == "group":
        dims = list(dimensions) or ["industry"]
        select = ", ".join([_select_group(dims), f"ROUND({metric.formula_sql}, 8) AS value"])
        group_by = ", ".join(str(i + 1) for i in range(len(dims)))
        sql = (
            f"SELECT {select}\nFROM {metric.source}\nWHERE {where_sql}\n"
            f"GROUP BY {group_by}\nORDER BY value DESC"
        )
        if limit:
            sql += f"\nLIMIT {int(limit)}"
        return SQLPlan(sql, params, metric, start, end, f"{metric.metric_name}分维度对比", "total")

    sql = (
        f"SELECT ROUND({metric.formula_sql}, 8) AS value\n"
        f"FROM {metric.source}\nWHERE {where_sql}"
    )
    return SQLPlan(sql, params, metric, start, end, f"{metric.metric_name}总览", "total")


def build_query(spec: QuerySpec, end_month: str, data_start: str) -> SQLPlan:
    metric = METRICS[spec.metric_key]
    start, end = resolve_window(spec, end_month, data_start)

    if spec.intent == INTENT_TREND:
        return build_metric_query(metric.metric_id, spec.filters, start, end, spec.dimensions, "trend")

    if spec.intent in (INTENT_RANK, INTENT_COMPARE, INTENT_ATTRIBUTION, INTENT_ANOMALY):
        dims = spec.dimensions or (["industry"] if spec.intent == INTENT_RANK else ["customer_type"])
        rank_limit = spec.top_n if spec.intent == INTENT_RANK else None
        return build_metric_query(
            metric.metric_id, spec.filters, start, end, dims, "group", limit=rank_limit
        )

    return build_metric_query(metric.metric_id, spec.filters, start, end, (), "scalar")


def build_trend_query(
    metric_key: str,
    filters: Dict[str, str],
    start: str,
    end: str,
    dims: Sequence[str] = (),
) -> SQLPlan:
    return build_metric_query(metric_key, filters, start, end, dims, "trend")


def build_component_query(
    metric_key: str,
    filters: Dict[str, str],
    start: str,
    end: str,
    dims: Sequence[str],
) -> SQLPlan:
    if metric_key not in COMPONENTS:
        raise SQLGenerationError(f"指标 {metric_key} 不支持分子/分母拆解")
    metric = METRICS[metric_key]
    num_expr, den_expr = COMPONENTS[metric_key]
    where, params = _where(metric, filters, start, end)

    if dims:
        select = ", ".join([*dims, f"{num_expr} AS num", f"{den_expr} AS den"])
        group_by = ", ".join(str(i + 1) for i in range(len(dims)))
        sql = (
            f"SELECT {select}\nFROM {metric.source}\nWHERE {' AND '.join(where)}\n"
            f"GROUP BY {group_by}"
        )
    else:
        sql = f"SELECT {num_expr} AS num, {den_expr} AS den\nFROM {metric.source}\nWHERE {' AND '.join(where)}"
    return SQLPlan(sql, params, metric, start, end, f"{metric.metric_name}分子分母")


def build_concentration_query(
    filters: Dict[str, str], start: str, end: str, dim: str = "industry"
) -> SQLPlan:
    metric = METRICS["loan_amount"]
    if dim not in metric.dimensions:
        raise SQLGenerationError(f"不支持的集中度维度：{dim}")
    where, params = _where(metric, filters, start, end)
    sql = (
        f"SELECT {dim} AS dimension, SUM(amount) AS amount\n"
        f"FROM v_loan\nWHERE {' AND '.join(where)}\nGROUP BY 1 ORDER BY amount DESC"
    )
    return SQLPlan(sql, params, metric, start, end, f"{dim}份额")


def build_top_customers_query(
    filters: Dict[str, str], start: str, end: str, top_n: int = DEFAULT_TOP_N
) -> SQLPlan:
    metric = METRICS["overdue_rate"]
    where, params = _where(metric, filters, start, end)
    sql = (
        "SELECT customer_id, industry, region, customer_type, credit_rating, "
        "ROUND(SUM(balance), 2) AS balance, "
        "ROUND(SUM(overdue_amount), 2) AS overdue_amount, "
        "MAX(overdue_days) AS max_overdue_days, "
        "COUNT(DISTINCT loan_id) AS loan_count\n"
        "FROM v_loan_risk\n"
        f"WHERE {' AND '.join(where)}\n"
        "GROUP BY customer_id, industry, region, customer_type, credit_rating\n"
        "ORDER BY overdue_amount DESC\n"
        f"LIMIT {int(top_n)}"
    )
    return SQLPlan(sql, params, metric, start, end, "高风险客户名单")


def build_schema_query(keyword: Optional[str] = None) -> SQLPlan:
    """占位：Schema 查询由 get_schema 工具在 Python 侧完成。"""
    raise SQLGenerationError("Schema 查询不需要生成 SQL")
