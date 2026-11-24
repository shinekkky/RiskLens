"""通用工具：月份运算、格式化、Markdown 表格、路径解析。"""
from __future__ import annotations

from datetime import date
from typing import Any, Iterable, Sequence

import pandas as pd


def parse_month(month: str) -> tuple[int, int]:
    year, mon = month.split("-")[:2]
    return int(year), int(mon)


def shift_month(month: str, delta: int) -> str:
    """月份加减，delta 可为负。"""
    year, mon = parse_month(month)
    index = year * 12 + (mon - 1) + delta
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def month_range(start: str, end: str) -> list[str]:
    """闭区间月份序列。"""
    if start > end:
        raise ValueError(f"起始月份不能晚于结束月份：{start} > {end}")
    months: list[str] = []
    current = start
    while current <= end:
        months.append(current)
        current = shift_month(current, 1)
    return months


def last_n_months(end: str, n: int) -> list[str]:
    return month_range(shift_month(end, -(n - 1)), end)


def month_of_date(value: str | date | pd.Timestamp) -> str:
    if isinstance(value, (date, pd.Timestamp)):
        return value.strftime("%Y-%m")
    return str(value)[:7]


def pct(value: float | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value * 100:.{digits}f}%"


def pp(value: float | None, digits: int = 2) -> str:
    """百分点（比率差）。"""
    if value is None or pd.isna(value):
        return "-"
    return f"{value * 100:+.{digits}f}pp"


def money(value: float | None, digits: int = 0) -> str:
    if value is None or pd.isna(value):
        return "-"
    if abs(value) >= 1e8:
        return f"¥{value / 1e8:.2f}亿"
    if abs(value) >= 1e4:
        return f"¥{value / 1e4:.1f}万"
    return f"¥{value:,.{digits}f}"


def number(value: float | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:,.{digits}f}"


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """不依赖 tabulate 的 Markdown 表格。"""
    header = "| " + " | ".join(str(h) for h in headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join([header, divider, *body])


def safe_float(value, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return default if pd.isna(result) else result


def signed_money(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    sign = "+" if value >= 0 else "-"
    return sign + money(abs(value))


def format_metric_value(metric: dict | str, value: float | None) -> str:
    """按指标单位格式化数值（% / 元 / 笔 / 其他）。"""
    unit = metric.get("unit", "") if isinstance(metric, dict) else metric
    if value is None or pd.isna(value):
        return "-"
    if unit == "%":
        return f"{value * 100:.2f}%"
    if unit == "元":
        return money(value)
    if unit == "笔":
        return f"{value:,.0f}笔"
    return f"{value:,.2f}"


def format_metric_delta(metric: dict | str, value: float | None) -> str:
    unit = metric.get("unit", "") if isinstance(metric, dict) else metric
    if value is None or pd.isna(value):
        return "-"
    if unit == "%":
        return f"{value * 100:+.2f}pp"
    if unit == "元":
        return signed_money(value)
    if unit == "笔":
        return f"{value:+,.0f}笔"
    return f"{value:+,.2f}"


def resolve_path(data: Any, path: str) -> Any:
    """按 `a.b.0.c` 形式的路径读取嵌套 dict/list，找不到返回 None。"""
    current = data
    if not path:
        return current
    for token in path.split("."):
        if isinstance(current, dict):
            current = current.get(token)
        elif isinstance(current, list):
            try:
                current = current[int(token)]
            except (ValueError, IndexError):
                return None
        else:
            return None
        if current is None:
            return None
    return current
