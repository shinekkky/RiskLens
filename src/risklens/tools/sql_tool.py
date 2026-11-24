"""SQL 工具：执行已校验 SQL；Schema 检索。"""
from __future__ import annotations

from ..db import query_df
from ..nl2sql.validator import validate_sql
from ..semantic.schema import TABLES, find_tables, get_table
from .base import BaseTool, EmptyDataError, SchemaMismatchError, evidence_payload
from .schemas import ToolContext, ToolResult


class ExecuteSqlTool(BaseTool):
    name = "execute_sql"
    description = "执行经过只读/白名单/单语句校验的 SQL，返回结果集"
    input_schema = {
        "type": "object",
        "properties": {
            "sql": {"type": "string"},
            "params": {"type": "array"},
            "limit": {"type": "integer"},
        },
        "required": ["sql"],
        "additionalProperties": False,
    }

    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        sql = arguments.get("sql", "")
        params = list(arguments.get("params") or [])
        limit = max(1, min(int(arguments.get("limit", 1000)), 100_000))

        report = validate_sql(sql)
        df = query_df(context.db_path, report.guarded_sql, params, limit=limit)
        if df.empty:
            raise EmptyDataError("SQL 查询结果为空")

        records = df.to_dict("records")
        values = {"row_count": len(records), "columns": list(df.columns)}
        stored, truncated = evidence_payload(records)
        evidence = context.add_evidence(
            tool_name=self.name,
            args=arguments,
            sql=report.sql,
            params=params,
            data={
                "records": stored,
                "row_count": len(records),
                "columns": list(df.columns),
                "truncated": truncated,
            },
            values=values,
            definition={},
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "sql": report.sql,
                "columns": list(df.columns),
                "records": records,
                "row_count": len(records),
            },
            evidence_ids=[evidence.evidence_id],
        )


class GetSchemaTool(BaseTool):
    name = "get_schema"
    description = "检索表结构、字段含义与可用维度"
    input_schema = {
        "type": "object",
        "properties": {
            "table": {"type": "string"},
            "keyword": {"type": "string"},
        },
        "additionalProperties": False,
    }

    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        table = arguments.get("table")
        keyword = arguments.get("keyword")
        if table:
            try:
                specs = [get_table(table)]
            except KeyError as exc:
                raise SchemaMismatchError(str(exc)) from exc
        elif keyword:
            specs = find_tables(keyword)
            if not specs:
                raise SchemaMismatchError(f"未找到与「{keyword}」匹配的表")
        else:
            specs = list(TABLES.values())

        payload = [
            {
                "name": spec.name,
                "description": spec.description,
                "grain": spec.grain,
                "columns": [
                    {
                        "name": column.name,
                        "dtype": column.dtype,
                        "description": column.description,
                        "pii": column.pii,
                    }
                    for column in spec.columns
                ],
            }
            for spec in specs
        ]
        evidence = context.add_evidence(
            tool_name=self.name,
            args=arguments,
            data={"tables": payload},
            values={"table_count": len(payload), "tables": [item["name"] for item in payload]},
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            data={"tables": payload},
            evidence_ids=[evidence.evidence_id],
        )
