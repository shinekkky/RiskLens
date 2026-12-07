"""执行前 SQL 预览：预测决策时点可观测的 SQL 结构特征。

为什么要预览
------------
4.2 要求把「SQL 长度、JOIN 数量」作为任务特征使用。但真实 SQL 是在工具内部
生成、随后才执行的，直接用执行期观测到的 SQL 长度会构成信息泄漏
（长度往往已经被失败与否影响了）。

本模块在**执行前**用与工具完全相同的生成器渲染出「将要执行的 SQL」，
再从文本中解析结构特征。由于语义层是单视图模型，生成的 SQL 不含 JOIN，
``join_count`` 恒为 0 —— 这一点在特征装配阶段会被显式丢弃，而不是
静默进入模型。

窗口裁剪采用宽松语义：工具内部用 ``clamp_window`` 严格裁剪，越界会直接
抛错；预览则尽量渲染出 SQL 文本，避免「是否渲染成功」本身泄漏标签。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..nl2sql.generator import SQLPlan
from ..semantic.catalog import METRICS

# 无 SQL 的工具（纯元数据 / 校验类）
NO_SQL_TOOLS = frozenset({"get_metric", "get_schema", "verify_evidence"})

# Python 计算且内部走多段查询的指标：无法用单条 SQL 预览
_PYTHON_METRICS = frozenset({"expected_loss"})

_WHERE_SPLIT = re.compile(r"\bAND\b", re.IGNORECASE)
#: BETWEEN x AND y 里的 AND 不是条件分隔符，必须先剔除，否则条件数会多算
_BETWEEN = re.compile(r"\bBETWEEN\b[^()]*?\bAND\b", re.IGNORECASE)
_AGGREGATE = re.compile(
    r"\b(SUM|COUNT|AVG|MIN|MAX|ROUND|ABS|COALESCE)\s*\(", re.IGNORECASE
)
_CASE = re.compile(r"\bCASE\b", re.IGNORECASE)
_SUBQUERY = re.compile(r"\bSELECT\b", re.IGNORECASE)


@dataclass
class SqlStructure:
    """一条 SQL 的结构特征（全部来自文本，可安全用于预测）。"""

    has_sql: bool = False
    sql_length: int = 0
    join_count: int = 0
    filter_count: int = 0
    select_count: int = 0
    aggregate_count: int = 0
    case_when_count: int = 0
    subquery_count: int = 0
    has_group_by: bool = False
    has_order_by: bool = False
    has_limit: bool = False
    param_count: int = 0
    tables: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "has_sql": self.has_sql,
            "sql_length": self.sql_length,
            "join_count": self.join_count,
            "filter_count": self.filter_count,
            "select_count": self.select_count,
            "aggregate_count": self.aggregate_count,
            "case_when_count": self.case_when_count,
            "subquery_count": self.subquery_count,
            "has_group_by": self.has_group_by,
            "has_order_by": self.has_order_by,
            "has_limit": self.has_limit,
            "param_count": self.param_count,
            "tables": list(self.tables),
        }


def _lenient_clamp(start: str, end: str, data_start: str, data_end: str) -> tuple[str, str]:
    """与 clamp_window 同语义，但不抛错；越界时保留原值以便渲染。"""
    try:
        s = max(start, data_start) if start and data_start else start
        e = min(end, data_end) if end and data_end else end
    except TypeError:
        return start, end
    if s and e and s > e:
        return start, end
    return s, e


def planned_sql(
    tool_name: str,
    arguments: dict,
    *,
    data_start: str = "",
    data_end: str = "",
) -> str:
    """渲染该工具调用将要执行的 SQL；无法渲染时返回空串。"""
    plan = planned_sql_plan(tool_name, arguments, data_start=data_start, data_end=data_end)
    return plan.sql if plan else ""


def planned_sql_plan(
    tool_name: str,
    arguments: dict,
    *,
    data_start: str = "",
    data_end: str = "",
) -> SQLPlan | None:
    """渲染该工具调用将要执行的 SQL **及其绑定参数**。

    SQL 与参数必须一起返回：探针要用参数化查询复现真实执行，
    若只拿 SQL 而丢了绑定参数，探针就会在没有过滤条件的情况下执行，
    结果失去意义。
    """
    if tool_name in NO_SQL_TOOLS:
        return None
    try:
        return _render(tool_name, arguments or {}, data_start, data_end)
    except Exception:  # noqa: BLE001 - 预览失败不应影响主流程
        return None


def _render(
    tool_name: str,
    arguments: dict,
    data_start: str,
    data_end: str,
) -> SQLPlan:
    from ..nl2sql.generator import (
        build_component_query,
        build_concentration_query,
        build_metric_query,
        build_top_customers_query,
        build_trend_query,
    )

    metric_id = str(arguments.get("metric_id") or "")
    metric = METRICS.get(metric_id)
    filters = dict(arguments.get("filters") or {})
    start = str(arguments.get("start") or "")
    end = str(arguments.get("end") or "")
    start, end = _lenient_clamp(start, end, data_start, data_end)

    if tool_name == "query_metric":
        if metric_id in _PYTHON_METRICS:
            raise ValueError("python 计算指标无单条 SQL")
        if metric_id in ("industry_hhi", "industry_cr3"):
            return build_concentration_query(filters, start, end, "industry")
        mode = str(arguments.get("mode") or "scalar")
        dims = list(arguments.get("dimensions") or [])
        return build_metric_query(metric_id, filters, start, end, dims, mode)

    if tool_name in ("analyze_trend", "detect_anomaly"):
        if metric is not None and metric.computation == "python":
            raise ValueError("python 计算指标无趋势 SQL")
        return build_trend_query(metric_id, filters, start, end)

    if tool_name == "attribute_risk_change":
        if metric is None or metric_id not in _RATE_COMPONENTS:
            raise ValueError("该指标不支持归因")
        base_start = str(arguments.get("base_start") or "")
        base_end = str(arguments.get("base_end") or "")
        base_start, base_end = _lenient_clamp(base_start, base_end, data_start, data_end)
        dims = list(arguments.get("dimensions") or [])
        group = dims[0] if dims else ""
        if group == "customer_cohort":
            group = "customer_type"
        if not group:
            raise ValueError("缺少归因维度")
        return build_component_query(metric_id, filters, start, end, [group])

    if tool_name == "get_concentration":
        dim = str(arguments.get("dim") or "industry")
        return build_concentration_query(filters, start, end, dim)

    if tool_name == "rank_risky_customers":
        top_n = int(arguments.get("top_n") or 20)
        return build_top_customers_query(filters, start, end, top_n=top_n)

    raise ValueError(f"不支持的工具：{tool_name}")


def _rate_components() -> frozenset:
    from ..semantic.catalog import RATE_COMPONENTS

    return frozenset(RATE_COMPONENTS)


_RATE_COMPONENTS = _rate_components()


_TABLE_REF = re.compile(r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)


def sql_structure(sql: str, params: list | None = None) -> SqlStructure:
    """从 SQL 文本解析结构特征。"""
    if not sql or not sql.strip():
        return SqlStructure()
    text = sql.strip()
    upper = text.upper()
    # WHERE 可能紧跟换行，不能用 " WHERE " 空格匹配
    where_match = re.search(r"\bWHERE\b", upper)
    where_idx = where_match.start() if where_match else -1
    where = text[where_match.end():] if where_match else ""
    where = re.split(r"\bGROUP BY\b|\bORDER BY\b|\bLIMIT\b", where, flags=re.IGNORECASE)[0]
    # 先把 BETWEEN ... AND ... 整体保护起来，避免把它的 AND 当成条件分隔符
    where = _BETWEEN.sub("BETWEEN_CLAUSE", where)
    filters = [part for part in _WHERE_SPLIT.split(where) if part.strip()]
    select_part = text[:where_idx] if where_idx >= 0 else text
    select_items = select_part.split("SELECT", 1)[-1]
    select_count = len(
        [part for part in select_items.split(",") if part.strip()]
    )
    return SqlStructure(
        has_sql=True,
        sql_length=len(text),
        join_count=len(re.findall(r"\bJOIN\b", upper)),
        filter_count=len(filters),
        select_count=max(select_count, 1),
        aggregate_count=len(_AGGREGATE.findall(text)),
        case_when_count=len(_CASE.findall(text)),
        subquery_count=max(len(_SUBQUERY.findall(text)) - 1, 0),
        has_group_by="GROUP BY" in upper,
        has_order_by="ORDER BY" in upper,
        has_limit="LIMIT" in upper,
        param_count=len(params or []),
        tables=sorted(set(_TABLE_REF.findall(text))),
    )
