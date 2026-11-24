"""风险归因工具与集中度工具。"""
from __future__ import annotations

from ..analysis.attribution import decompose_by_customer_group, decompose_rate_change
from ..analysis.concentration import concentration_summary
from ..db import query_df
from ..nl2sql.generator import COMPONENTS, build_component_query, build_concentration_query
from ..nl2sql.validator import validate_sql
from ..semantic.catalog import get_metric
from .base import (
    BaseTool,
    EmptyDataError,
    MetricNotFoundError,
    UnsupportedOperationError,
)
from .metric_tool import clamp_window, validate_filters
from .schemas import ToolContext, ToolResult

COHORT_DIM = "customer_cohort"


def _window_payload(arguments: dict) -> tuple[str, str, str, str]:
    base_start = arguments.get("base_start")
    base_end = arguments.get("base_end")
    current_start = arguments.get("current_start")
    current_end = arguments.get("current_end")
    if not all([base_start, base_end, current_start, current_end]):
        raise ValueError("归因工具需要 base_start/base_end/current_start/current_end")
    return base_start, base_end, current_start, current_end


class AttributeRiskChangeTool(BaseTool):
    name = "attribute_risk_change"
    description = "把指标变化分解为风险效应、结构效应与交互效应，支持行业/客户类型/新老客"
    input_schema = {
        "type": "object",
        "properties": {
            "metric_id": {"type": "string"},
            "filters": {"type": "object"},
            "base_start": {"type": "string"},
            "base_end": {"type": "string"},
            "current_start": {"type": "string"},
            "current_end": {"type": "string"},
            "dimensions": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "metric_id",
            "base_start",
            "base_end",
            "current_start",
            "current_end",
        ],
        "additionalProperties": False,
    }

    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        metric_id = arguments.get("metric_id", "")
        try:
            metric = get_metric(metric_id)
        except KeyError as exc:
            raise MetricNotFoundError(str(exc)) from exc
        if metric_id not in COMPONENTS:
            raise UnsupportedOperationError(f"指标「{metric.metric_name}」不支持比率变化归因")

        filters = validate_filters(arguments.get("filters"))
        base_start, base_end, cur_start, cur_end = _window_payload(arguments)
        base_start, base_end = clamp_window(base_start, base_end, context.data_start, context.data_end)
        cur_start, cur_end = clamp_window(cur_start, cur_end, context.data_start, context.data_end)
        if base_end >= cur_start:
            raise ValueError(f"基期 {base_start}~{base_end} 与当期 {cur_start}~{cur_end} 重叠")

        dimensions = list(arguments.get("dimensions") or ["industry", "customer_type", COHORT_DIM])
        payload: dict[str, dict] = {}
        values: dict[str, dict] = {}
        identity: dict[str, dict] = {}

        for dim in dimensions:
            group_col = "customer_type" if dim == COHORT_DIM else dim
            if group_col not in metric.dimensions and group_col not in ("industry", "customer_type"):
                raise UnsupportedOperationError(f"指标「{metric.metric_name}」不支持维度：{group_col}")

            base_plan = build_component_query(metric_id, filters, base_start, base_end, [group_col])
            cur_plan = build_component_query(metric_id, filters, cur_start, cur_end, [group_col])
            base = query_df(
                context.db_path, validate_sql(base_plan.sql).guarded_sql, base_plan.params
            )
            current = query_df(
                context.db_path, validate_sql(cur_plan.sql).guarded_sql, cur_plan.params
            )
            if base.empty or current.empty:
                raise EmptyDataError(
                    f"维度 {group_col} 在基期或当期无数据，无法归因"
                )

            if dim == COHORT_DIM:
                decomp = decompose_by_customer_group(base, current, group_col)
            else:
                decomp = decompose_rate_change(base, current, group_col)

            records = decomp.to_dict("records")
            total_delta = float(decomp.attrs.get("total_delta", 0.0))
            base_rate = float(decomp.attrs.get("total_base_rate", 0.0))
            current_rate = float(decomp.attrs.get("total_current_rate", 0.0))
            top = records[0] if records else {}
            effect_sum = sum(
                float(row["risk_effect"]) + float(row["mix_effect"]) + float(row["interaction"])
                for row in records
            )

            payload[dim] = {
                "group_col": group_col,
                "records": records,
                "total_delta": total_delta,
                "base_rate": base_rate,
                "current_rate": current_rate,
                "top": top,
                "effect_sum": effect_sum,
            }
            identity[dim] = {
                "effect_sum": effect_sum,
                "total_delta": total_delta,
                "passed": abs(effect_sum - total_delta) <= 1e-8,
            }
            values[dim] = {
                "top_name": str(top.get(group_col, "")),
                "top_contribution": float(top.get("contribution", 0.0)),
                "top_contribution_share": float(top.get("contribution_share", 0.0)),
                "top_risk_effect": float(top.get("risk_effect", 0.0)),
                "top_mix_effect": float(top.get("mix_effect", 0.0)),
                "top_interaction": float(top.get("interaction", 0.0)),
                "top_base_rate": float(top.get("base_rate", 0.0)),
                "top_current_rate": float(top.get("current_rate", 0.0)),
                "total_delta": total_delta,
                "base_rate": base_rate,
                "current_rate": current_rate,
            }
            # 新老客维度额外给出新客/存量客户贡献
            if dim == COHORT_DIM:
                by_name = {row[group_col]: row for row in records}
                for name, key in (("新增客户", "new"), ("存量客户", "existing")):
                    row = by_name.get(name)
                    if row:
                        values[dim][f"{key}_contribution_share"] = float(
                            row.get("contribution_share", 0.0)
                        )
                        values[dim][f"{key}_risk_effect"] = float(row.get("risk_effect", 0.0))
                        values[dim][f"{key}_mix_effect"] = float(row.get("mix_effect", 0.0))

        base_plan = build_component_query(metric_id, filters, base_start, base_end, [])
        cur_plan = build_component_query(metric_id, filters, cur_start, cur_end, [])
        evidence = context.add_evidence(
            tool_name=self.name,
            metric_id=metric_id,
            args={
                "metric_id": metric_id,
                "filters": filters,
                "base_start": base_start,
                "base_end": base_end,
                "current_start": cur_start,
                "current_end": cur_end,
                "dimensions": dimensions,
            },
            sql=cur_plan.sql,
            params=cur_plan.params,
            data={
                "dimensions": {
                    dim: {
                        "records": item["records"],
                        "total_delta": item["total_delta"],
                        "base_rate": item["base_rate"],
                        "current_rate": item["current_rate"],
                    }
                    for dim, item in payload.items()
                },
                "identity": identity,
                "truncated": False,
            },
            values=values,
            definition=metric.to_dict(),
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "metric": metric.to_dict(),
                "base_window": [base_start, base_end],
                "current_window": [cur_start, cur_end],
                "dimensions": payload,
                "identity": identity,
            },
            evidence_ids=[evidence.evidence_id],
        )


class GetConcentrationTool(BaseTool):
    name = "get_concentration"
    description = "计算行业集中度 HHI、CR3 与基期以来的份额迁移"
    input_schema = {
        "type": "object",
        "properties": {
            "filters": {"type": "object"},
            "start": {"type": "string"},
            "end": {"type": "string"},
            "base_start": {"type": "string"},
            "base_end": {"type": "string"},
            "dim": {"type": "string", "enum": ["industry", "region", "customer_type", "channel"]},
        },
        "required": ["start", "end"],
        "additionalProperties": False,
    }

    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        filters = validate_filters(arguments.get("filters"))
        start, end = clamp_window(
            arguments["start"], arguments["end"], context.data_start, context.data_end
        )
        dim = arguments.get("dim", "industry")
        base_start = arguments.get("base_start")
        base_end = arguments.get("base_end")

        cur_plan = build_concentration_query(filters, start, end, dim)
        current = query_df(
            context.db_path, validate_sql(cur_plan.sql).guarded_sql, cur_plan.params
        )
        if current.empty:
            raise EmptyDataError(f"{dim} 在 {start} ~ {end} 无份额数据")

        base = None
        base_plan = None
        if base_start and base_end:
            base_start, base_end = clamp_window(
                base_start, base_end, context.data_start, context.data_end
            )
            base_plan = build_concentration_query(filters, base_start, base_end, dim)
            base = query_df(
                context.db_path, validate_sql(base_plan.sql).guarded_sql, base_plan.params
            )

        summary = concentration_summary(current, base, "dimension")
        values = {
            "hhi": summary["hhi"],
            "cr3": summary["cr3"],
            "delta_hhi": summary["delta_hhi"],
            "top_dimension": summary["top_dimension"],
            "top_share": summary["top_share"],
            "level": summary["level"],
        }
        evidence = context.add_evidence(
            tool_name=self.name,
            metric_id="industry_hhi" if dim == "industry" else "loan_amount",
            args=arguments,
            sql=cur_plan.sql,
            params=cur_plan.params,
            data={
                "shares": summary.get("shares", []),
                "share_shift": summary.get("share_shift", []),
                "base_hhi": summary.get("base_hhi"),
            },
            values=values,
            definition=get_metric("industry_hhi" if dim == "industry" else "loan_amount").to_dict(),
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "start": start,
                "end": end,
                "base_window": [base_start, base_end] if base_start else None,
                "dimension": dim,
                **summary,
            },
            evidence_ids=[evidence.evidence_id],
        )
