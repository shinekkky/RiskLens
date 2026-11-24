"""工具层：统一接口、注册中心与 10 个可独立调用的风险分析工具。"""
from .anomaly_tool import DetectAnomalyTool
from .attribution_tool import AttributeRiskChangeTool, GetConcentrationTool
from .base import (
    BaseTool,
    EmptyDataError,
    MetricNotFoundError,
    SchemaMismatchError,
    SecurityViolation,
    ToolError,
    UnsupportedOperationError,
    classify_exception,
)
from .customer_tool import RankRiskyCustomersTool
from .evidence_tool import VerifyEvidenceTool
from .metric_tool import GetMetricTool, QueryMetricTool
from .registry import ToolNotFoundError, ToolRegistry
from .schemas import Evidence, EvidenceStore, ToolContext, ToolResult, to_jsonable
from .sql_tool import ExecuteSqlTool, GetSchemaTool
from .trend_tool import AnalyzeTrendTool

__all__ = [
    "AnalyzeTrendTool",
    "AttributeRiskChangeTool",
    "BaseTool",
    "DetectAnomalyTool",
    "EmptyDataError",
    "Evidence",
    "EvidenceStore",
    "ExecuteSqlTool",
    "GetConcentrationTool",
    "GetMetricTool",
    "GetSchemaTool",
    "MetricNotFoundError",
    "QueryMetricTool",
    "RankRiskyCustomersTool",
    "SchemaMismatchError",
    "SecurityViolation",
    "ToolContext",
    "ToolError",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolResult",
    "UnsupportedOperationError",
    "VerifyEvidenceTool",
    "classify_exception",
    "default_registry",
    "to_jsonable",
]


def default_registry() -> ToolRegistry:
    """构造包含全部工具的注册中心。

    Planner 只能从这里按名字取工具；新增工具只需注册，无需修改 Agent 主流程。
    """
    registry = ToolRegistry()
    registry.register_many(
        [
            GetMetricTool(),
            QueryMetricTool(),
            AnalyzeTrendTool(),
            DetectAnomalyTool(),
            AttributeRiskChangeTool(),
            RankRiskyCustomersTool(),
            GetConcentrationTool(),
            GetSchemaTool(),
            ExecuteSqlTool(),
            VerifyEvidenceTool(),
        ]
    )
    return registry
