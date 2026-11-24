"""异常诊断工具：稳健 Z 分数与 EWMA 控制图。"""
from __future__ import annotations

from ..analysis.anomaly import anomaly_summary, ewma_control_chart
from ..db import query_df
from ..nl2sql.generator import build_trend_query
from ..nl2sql.validator import validate_sql
from ..semantic.catalog import get_metric
from .base import BaseTool, EmptyDataError, MetricNotFoundError, UnsupportedOperationError, evidence_payload
from .metric_tool import clamp_window, validate_filters
from .schemas import ToolContext, ToolResult


class DetectAnomalyTool(BaseTool):
    name = "detect_anomaly"
    description = "在指标时间序列上识别异常点与均值漂移"
    input_schema = {
        "type": "object",
        "properties": {
            "metric_id": {"type": "string"},
            "filters": {"type": "object"},
            "start": {"type": "string"},
            "end": {"type": "string"},
            "threshold": {"type": "number"},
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
                f"指标 {metric.metric_name} 不支持时间序列异常检测"
            )
        filters = validate_filters(arguments.get("filters"))
        start, end = clamp_window(
            arguments["start"], arguments["end"], context.data_start, context.data_end
        )
        threshold = float(arguments.get("threshold", 2.2))

        plan = build_trend_query(metric_id, filters, start, end)
        report = validate_sql(plan.sql)
        df = query_df(context.db_path, report.guarded_sql, plan.params)
        if df.empty:
            raise EmptyDataError(f"指标 {metric_id} 在 {start} ~ {end} 无数据")

        anomalies = anomaly_summary(df, threshold=threshold)
        control = ewma_control_chart(df)
        out_of_control = int(control["out_of_control"].sum()) if "out_of_control" in control else 0

        records = df.to_dict("records")
        top = anomalies[0] if anomalies else None
        values = {
            "anomaly_count": len(anomalies),
            "threshold": threshold,
            "out_of_control_count": out_of_control,
            "top_period": top["period"] if top else None,
            "top_z": top["robust_z"] if top else 0.0,
            "top_value": top["value"] if top else None,
            "top_direction": top["direction"] if top else None,
        }

        stored, truncated = evidence_payload(records)
        evidence = context.add_evidence(
            tool_name=self.name,
            metric_id=metric_id,
            args=arguments,
            sql=plan.sql,
            params=plan.params,
            data={
                "records": stored,
                "anomalies": anomalies,
                "out_of_control_count": out_of_control,
                "row_count": len(records),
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
                "anomalies": anomalies,
                "threshold": threshold,
                "out_of_control_count": out_of_control,
                "records": records,
            },
            evidence_ids=[evidence.evidence_id],
        )
