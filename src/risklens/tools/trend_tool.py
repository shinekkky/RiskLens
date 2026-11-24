"""趋势分析工具：输出趋势摘要、变点与月度序列。"""
from __future__ import annotations

from ..analysis.trend import detect_change_points, summarize
from ..db import query_df
from ..nl2sql.generator import build_trend_query
from ..nl2sql.validator import validate_sql
from ..semantic.catalog import get_metric
from .base import BaseTool, EmptyDataError, MetricNotFoundError, UnsupportedOperationError, evidence_payload
from .metric_tool import clamp_window, validate_filters
from .schemas import ToolContext, ToolResult


class AnalyzeTrendTool(BaseTool):
    name = "analyze_trend"
    description = "分析指标在时间窗口内的趋势、首末变化与变点"
    input_schema = {
        "type": "object",
        "properties": {
            "metric_id": {"type": "string"},
            "filters": {"type": "object"},
            "start": {"type": "string"},
            "end": {"type": "string"},
            "dimensions": {"type": "array", "items": {"type": "string"}},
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
        if metric.computation == "python":
            raise UnsupportedOperationError(
                f"指标 {metric.metric_name} 不支持按月趋势分析，请使用 query_metric"
            )
        filters = validate_filters(arguments.get("filters"))
        start, end = clamp_window(
            arguments["start"], arguments["end"], context.data_start, context.data_end
        )
        dims = list(arguments.get("dimensions") or [])
        for dim in dims:
            if dim not in metric.dimensions:
                raise ValueError(f"指标「{metric.metric_name}」不支持维度：{dim}")
        if dims:
            raise UnsupportedOperationError("趋势工具当前只输出单序列，请勿传 dimensions")

        plan = build_trend_query(metric_id, filters, start, end)
        report = validate_sql(plan.sql)
        df = query_df(context.db_path, report.guarded_sql, plan.params)
        if df.empty:
            raise EmptyDataError(f"指标 {metric_id} 在 {start} ~ {end} 无趋势数据")

        summary = summarize(df)
        change_points = detect_change_points(df, window=3, z_threshold=3.0)
        change_points = sorted(change_points, key=lambda item: abs(item["z_score"]), reverse=True)[:3]
        change_points = sorted(change_points, key=lambda item: item["period"])

        records = df.to_dict("records")
        values = {
            key: summary.get(key)
            for key in (
                "first",
                "latest",
                "change",
                "pct_change",
                "max_value",
                "max_period",
                "direction",
                "first_period",
                "latest_period",
            )
        }
        values["change_point_count"] = len(change_points)

        stored, truncated = evidence_payload(records)
        evidence = context.add_evidence(
            tool_name=self.name,
            metric_id=metric_id,
            args=arguments,
            sql=plan.sql,
            params=plan.params,
            data={
                "records": stored,
                "row_count": len(records),
                "summary": summary,
                "change_points": change_points,
                "truncated": truncated,
            },
            values=values,
            definition=metric.to_dict(),
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "metric": metric.to_dict(),
                "start": start,
                "end": end,
                "records": records,
                "summary": summary,
                "change_points": change_points,
            },
            evidence_ids=[evidence.evidence_id],
        )
