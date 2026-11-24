"""语义层：指标目录与 Schema 注册表。"""
from .catalog import (
    CATEGORY_ORDER,
    DIM_LABELS,
    DIM_VALUES,
    DIRECTION_LABELS,
    METRICS,
    Metric,
    dimension_catalog_text,
    find_metric,
    get_metric,
    list_metrics,
    metric_catalog_text,
    metrics_by_category,
)
from .schema import ALLOWED_COLUMNS, ALLOWED_TABLES, TABLES, find_tables, get_table, schema_context

__all__ = [
    "CATEGORY_ORDER",
    "DIM_LABELS",
    "DIM_VALUES",
    "DIRECTION_LABELS",
    "METRICS",
    "Metric",
    "dimension_catalog_text",
    "find_metric",
    "get_metric",
    "list_metrics",
    "metric_catalog_text",
    "metrics_by_category",
    "ALLOWED_COLUMNS",
    "ALLOWED_TABLES",
    "TABLES",
    "find_tables",
    "get_table",
    "schema_context",
]
