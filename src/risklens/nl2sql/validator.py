"""SQL 安全校验：只读、单语句、表白名单、行数保护。

即使 Planner 由 LLM 生成 SQL，也必须经过本模块才能执行。
安全边界（禁止写操作 / 未授权表）属于不可重试错误，Agent 不得反复尝试绕过。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import MAX_RESULT_ROWS
from ..semantic.schema import ALLOWED_TABLES

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|"
    r"ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|ANALYZE|"
    r"GRANT|REVOKE|SAVEPOINT|RELEASE|ROLLBACK|BEGIN|COMMIT"
    r")\b",
    re.IGNORECASE,
)
_TABLE_REF = re.compile(r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)
_COMMENT = re.compile(r"(--[^\n]*)|(/\*.*?\*/)", re.DOTALL)


class SQLValidationError(ValueError):
    """SQL 违反安全边界；Agent 不应重试。"""


@dataclass
class ValidationReport:
    sql: str
    tables: list[str]
    guarded_sql: str

    def to_dict(self) -> dict:
        return {"tables": self.tables, "guarded_sql": self.guarded_sql}


def _strip_comments(sql: str) -> str:
    return _COMMENT.sub("", sql)


def validate_sql(sql: str, allowed_tables: set[str] | frozenset[str] = ALLOWED_TABLES) -> ValidationReport:
    if not sql or not sql.strip():
        raise SQLValidationError("SQL 不能为空")

    cleaned = _strip_comments(sql).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    if ";" in cleaned:
        raise SQLValidationError("检测到多条语句，仅允许单条只读查询")

    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise SQLValidationError("仅允许 SELECT / WITH 查询")

    forbidden = _FORBIDDEN_KEYWORDS.search(cleaned)
    if forbidden:
        raise SQLValidationError(f"检测到禁止的关键字：{forbidden.group(0).upper()}")

    tables = _TABLE_REF.findall(cleaned)
    unknown = sorted({t for t in tables if t not in allowed_tables})
    if unknown:
        raise SQLValidationError(f"检测到未授权表：{unknown}；允许的表：{sorted(allowed_tables)}")

    if not tables:
        raise SQLValidationError("查询未引用任何已授权表")

    # 行数保护：外包一层，确保即使子查询没有 LIMIT 也不会全表返回
    guarded = f"SELECT * FROM (\n{cleaned}\n) AS _guard LIMIT {int(MAX_RESULT_ROWS)}"
    return ValidationReport(sql=cleaned, tables=tables, guarded_sql=guarded)
