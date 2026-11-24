"""高风险客户工具：排序、打分与处置标签。"""
from __future__ import annotations

from ..analysis.attribution import top_risk_customers
from ..db import query_df
from ..nl2sql.generator import build_top_customers_query
from ..nl2sql.validator import validate_sql
from ..semantic.catalog import get_metric
from .base import BaseTool, EmptyDataError, evidence_payload
from .metric_tool import clamp_window, validate_filters
from .schemas import ToolContext, ToolResult


class RankRiskyCustomersTool(BaseTool):
    name = "rank_risky_customers"
    description = "按风险暴露排序输出高风险客户名单与处置标签"
    input_schema = {
        "type": "object",
        "properties": {
            "filters": {"type": "object"},
            "start": {"type": "string"},
            "end": {"type": "string"},
            "top_n": {"type": "integer"},
            "high_risk_industries": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["start", "end"],
        "additionalProperties": False,
    }

    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        filters = validate_filters(arguments.get("filters"))
        start, end = clamp_window(
            arguments["start"], arguments["end"], context.data_start, context.data_end
        )
        top_n = max(1, min(int(arguments.get("top_n", 20)), 100))
        high_risk_industries = list(arguments.get("high_risk_industries") or [])

        plan = build_top_customers_query(filters, start, end, top_n=top_n)
        df = query_df(context.db_path, validate_sql(plan.sql).guarded_sql, plan.params)
        if df.empty:
            raise EmptyDataError(f"{start} ~ {end} 无客户风险数据")
        ranked = top_risk_customers(df, high_risk_industries, top_n=top_n)
        records = ranked.to_dict("records")
        total_overdue = float(ranked["overdue_amount"].sum())
        m3_count = int((ranked["max_overdue_days"] >= 90).sum())
        top = records[0]

        values = {
            "count": len(records),
            "total_overdue": total_overdue,
            "m3_count": m3_count,
            "top_customer": str(top["customer_id"]),
            "top_overdue": float(top["overdue_amount"]),
            "top_industry": str(top["industry"]),
            "top_overdue_days": int(top["max_overdue_days"]),
        }
        stored, truncated = evidence_payload(records)
        evidence = context.add_evidence(
            tool_name=self.name,
            metric_id="overdue_rate",
            args=arguments,
            sql=plan.sql,
            params=plan.params,
            data={"records": stored, "row_count": len(records), "truncated": truncated},
            values=values,
            definition=get_metric("overdue_rate").to_dict(),
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "start": start,
                "end": end,
                "top_n": top_n,
                "records": records,
                "total_overdue": total_overdue,
                "m3_count": m3_count,
            },
            evidence_ids=[evidence.evidence_id],
        )
