"""指标工具：查询指标定义与指标结果。"""
from __future__ import annotations

from ..analysis.concentration import concentration_summary
from ..analysis.loss import compute_expected_loss
from ..analysis.trend import summarize
from ..db import query_df
from ..nl2sql.generator import build_concentration_query, build_metric_query
from ..nl2sql.validator import validate_sql
from ..semantic.catalog import DIM_VALUES, Metric, get_metric
from .base import BaseTool, EmptyDataError, MetricNotFoundError, ToolError, evidence_payload
from .schemas import ToolContext, ToolResult


def _check_month(value: str, label: str) -> str:
    if not isinstance(value, str) or len(value) != 7 or value[4] != "-":
        raise ValueError(f"{label} 必须是 YYYY-MM 格式：{value}")
    try:
        int(value[:4])
        month = int(value[5:])
    except ValueError as exc:
        raise ValueError(f"{label} 必须是 YYYY-MM 格式：{value}") from exc
    if not 1 <= month <= 12:
        raise ValueError(f"{label} 月份非法：{value}")
    return value


def validate_filters(filters: dict | None) -> dict:
    filters = filters or {}
    for key, value in filters.items():
        if key not in DIM_VALUES:
            raise ToolError(f"不支持的过滤维度：{key}")
        if value not in DIM_VALUES[key]:
            raise ToolError(f"维度 {key} 不支持取值：{value}")
    return dict(filters)


def clamp_window(start: str, end: str, data_start: str, data_end: str) -> tuple[str, str]:
    start = max(_check_month(start, "start"), data_start)
    end = min(_check_month(end, "end"), data_end)
    if start > end:
        raise EmptyDataError(f"分析窗口 {start} ~ {end} 无重叠数据（数据范围 {data_start} ~ {data_end}）")
    return start, end


def _definition(metric: Metric) -> dict:
    return metric.to_dict()


class GetMetricTool(BaseTool):
    name = "get_metric"
    description = "查询指标定义、口径、来源、支持维度与口径限制"
    input_schema = {
        "type": "object",
        "properties": {"metric_id": {"type": "string"}},
        "required": ["metric_id"],
        "additionalProperties": False,
    }

    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        metric_id = arguments.get("metric_id", "")
        try:
            metric = get_metric(metric_id)
        except KeyError as exc:
            raise MetricNotFoundError(str(exc)) from exc
        definition = _definition(metric)
        evidence = context.add_evidence(
            tool_name=self.name,
            metric_id=metric_id,
            args=arguments,
            data={"metric": definition},
            values={"metric_id": metric_id, "metric_name": metric.metric_name},
            definition=definition,
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={"metric": definition},
            evidence_ids=[evidence.evidence_id],
        )


class QueryMetricTool(BaseTool):
    name = "query_metric"
    description = "按指标、时间窗口、过滤条件与维度查询指标结果"
    input_schema = {
        "type": "object",
        "properties": {
            "metric_id": {"type": "string"},
            "filters": {"type": "object"},
            "start": {"type": "string"},
            "end": {"type": "string"},
            "dimensions": {"type": "array", "items": {"type": "string"}},
            "mode": {"type": "string", "enum": ["scalar", "group", "trend"]},
        },
        "required": ["metric_id", "start", "end"],
        "additionalProperties": False,
    }

    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        metric_id = arguments.get("metric_id", "")
        try:
            metric = get_metric(metric_id)
        except KeyError as exc:
            raise MetricNotFoundError(str(exc)) from exc
        filters = validate_filters(arguments.get("filters"))
        start, end = clamp_window(
            arguments["start"], arguments["end"], context.data_start, context.data_end
        )
        dimensions = list(arguments.get("dimensions") or [])
        for dim in dimensions:
            if dim not in metric.dimensions:
                raise ToolError(f"指标「{metric.metric_name}」不支持维度：{dim}")
        mode = arguments.get("mode", "scalar")

        if metric.computation == "python":
            return self._run_python(metric, filters, start, end, arguments, context)

        plan = build_metric_query(metric_id, filters, start, end, dimensions, mode)
        report = validate_sql(plan.sql)
        df = query_df(context.db_path, report.guarded_sql, plan.params)
        if df.empty:
            raise EmptyDataError(f"指标 {metric_id} 在 {start} ~ {end} 无数据")

        records = df.to_dict("records")
        data: dict = {
            "metric": _definition(metric),
            "start": start,
            "end": end,
            "mode": mode,
            "columns": list(df.columns),
            "row_count": len(df),
            "records": records,
        }
        values: dict = {"row_count": len(records), "start": start, "end": end}
        if mode == "scalar" or len(df) == 1:
            value = float(df.iloc[0]["value"])
            data["value"] = value
            values["value"] = value
        if mode == "group" and "value" in df.columns:
            top = df.iloc[0]
            data["top"] = top.to_dict()
            values["top_value"] = float(top["value"])
            dim_cols = [c for c in df.columns if c not in ("value",)]
            if dim_cols:
                values["top_dimension_value"] = str(top[dim_cols[0]])
        if mode == "trend" and {"period", "value"}.issubset(df.columns):
            summary = summarize(df)
            data["summary"] = summary
            for key in ("first", "latest", "change", "pct_change", "max_value", "max_period", "direction"):
                values[key] = summary.get(key)

        stored_records, truncated = evidence_payload(records)
        evidence = context.add_evidence(
            tool_name=self.name,
            metric_id=metric_id,
            args=arguments,
            sql=plan.sql,
            params=plan.params,
            data={"records": stored_records, "row_count": len(records), "truncated": truncated},
            values=values,
            definition=_definition(metric),
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data=data,
            evidence_ids=[evidence.evidence_id],
        )

    def _run_python(
        self,
        metric: Metric,
        filters: dict,
        start: str,
        end: str,
        arguments: dict,
        context: ToolContext,
    ) -> ToolResult:
        if metric.metric_id == "expected_loss":
            result = compute_expected_loss(context.db_path, end, filters)
            values = {
                key: result[key]
                for key in ("expected_loss", "expected_loss_rate", "pd", "lgd", "ead", "recovery_rate")
            }
            values["value"] = result["expected_loss"]
            data = {
                "metric": _definition(metric),
                "start": start,
                "end": end,
                "mode": "scalar",
                "value": result["expected_loss"],
                **result,
            }
            evidence = context.add_evidence(
                tool_name=self.name,
                metric_id=metric.metric_id,
                args=arguments,
                data={**result, "truncated": False},
                values=values,
                definition=_definition(metric),
            )
            return ToolResult(self.name, True, data, evidence_ids=[evidence.evidence_id])

        if metric.metric_id in ("industry_hhi", "industry_cr3"):
            plan = build_concentration_query(filters, start, end, "industry")
            report = validate_sql(plan.sql)
            df = query_df(context.db_path, report.guarded_sql, plan.params)
            if df.empty:
                raise EmptyDataError(f"指标 {metric.metric_id} 在 {start} ~ {end} 无数据")
            summary = concentration_summary(df)
            value = summary["hhi"] if metric.metric_id == "industry_hhi" else summary["cr3"]
            values = {
                "value": float(value),
                "hhi": summary["hhi"],
                "cr3": summary["cr3"],
                "top_dimension": summary["top_dimension"],
                "top_share": summary["top_share"],
            }
            data = {
                "metric": _definition(metric),
                "start": start,
                "end": end,
                "mode": "scalar",
                "value": float(value),
                **summary,
            }
            evidence = context.add_evidence(
                tool_name=self.name,
                metric_id=metric.metric_id,
                args=arguments,
                sql=plan.sql,
                params=plan.params,
                data={"shares": summary.get("shares", []), "truncated": False},
                values=values,
                definition=_definition(metric),
            )
            return ToolResult(self.name, True, data, evidence_ids=[evidence.evidence_id])

        raise ToolError(f"指标 {metric.metric_id} 暂不支持查询")
