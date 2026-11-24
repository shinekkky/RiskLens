"""LLM Planner 的提示词与结构化输出 Schema。

分工：
- LLM 只做「意图识别 + 任务规划 + 工具选择」，不计算指标、不生成最终数字。
- Python 执行指标计算、统计检验与归因；SQL 只读查询；Validator 校验计划与 SQL。
"""
from __future__ import annotations

from ..semantic.catalog import (
    DIM_VALUES,
    METRICS,
    dimension_catalog_text,
    metric_catalog_text,
)
from ..tools import default_registry

TASK_METRIC_QUERY = "metric_query"
TASK_TREND = "trend_analysis"
TASK_ATTRIBUTION = "risk_attribution"
TASK_CUSTOMER = "customer_analysis"
TASK_COMPREHENSIVE = "comprehensive_diagnosis"

TASK_TYPES = (
    TASK_METRIC_QUERY,
    TASK_TREND,
    TASK_ATTRIBUTION,
    TASK_CUSTOMER,
    TASK_COMPREHENSIVE,
)

TASK_LABELS = {
    TASK_METRIC_QUERY: "指标查询",
    TASK_TREND: "趋势分析",
    TASK_ATTRIBUTION: "风险归因",
    TASK_CUSTOMER: "客户风险分析",
    TASK_COMPREHENSIVE: "综合风险诊断",
}

# Planner 可选择的工具；execute_sql 由恢复/高级流程使用，不直接开放给 Planner。
PLANNER_TOOLS = (
    "get_metric",
    "query_metric",
    "analyze_trend",
    "detect_anomaly",
    "attribute_risk_change",
    "rank_risky_customers",
    "get_concentration",
    "get_schema",
    "verify_evidence",
)

# 每类任务至少需要的工具（verify_evidence 统一在结论生成后执行）
TASK_MIN_TOOLS = {
    TASK_METRIC_QUERY: ("get_metric", "query_metric", "verify_evidence"),
    TASK_TREND: ("get_metric", "query_metric", "analyze_trend", "verify_evidence"),
    TASK_ATTRIBUTION: (
        "get_metric",
        "query_metric",
        "detect_anomaly",
        "attribute_risk_change",
        "verify_evidence",
    ),
    TASK_CUSTOMER: ("get_metric", "rank_risky_customers", "verify_evidence"),
    TASK_COMPREHENSIVE: (
        "get_metric",
        "query_metric",
        "analyze_trend",
        "detect_anomaly",
        "attribute_risk_change",
        "rank_risky_customers",
        "get_concentration",
        "verify_evidence",
    ),
}

EXTRA_DIMENSIONS = ("customer_cohort",)

SYSTEM_PROMPT = """你是 RiskLens 的分析规划器（Planner），服务于消费金融 / 信贷风险管理团队。

你的职责只有三件事：
1. 理解用户的业务问题；
2. 从给定指标目录中选择最合适的指标；
3. 输出一份可执行的分析计划，列出需要调用的工具。

严格约束：
- 你**不计算任何指标，不生成任何数字，不直接回答业务问题**。
- 指标只能从给定目录中选择，维度、过滤值、工具名只能从白名单中选择。
- 如果问题信息不足，选择最保守的默认指标（overdue_rate）与最近 3 个月窗口，不要编造过滤条件。
- 综合诊断类问题（包含“为什么/原因/恶化/风险上升”等）应组合趋势、异常、归因与客户名单工具，而不是只查一个数。
- 只输出 JSON，字段必须符合给定 Schema，不要输出 Markdown 或解释性文字。
"""


def plan_json_schema() -> dict:
    """固定的结构化输出 JSON Schema。"""
    metric_ids = sorted(METRICS)
    dimension_ids = list(DIM_VALUES) + list(EXTRA_DIMENSIONS)
    return {
        "type": "object",
        "properties": {
            "task_type": {"type": "string", "enum": list(TASK_TYPES)},
            "metric_id": {"type": "string", "enum": metric_ids},
            "filters": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "dimension": {"type": "string", "enum": list(DIM_VALUES)},
                        "value": {"type": "string"},
                    },
                    "required": ["dimension", "value"],
                    "additionalProperties": False,
                },
            },
            "dimensions": {
                "type": "array",
                "items": {"type": "string", "enum": dimension_ids},
            },
            "time_window": {
                "type": "object",
                "properties": {
                    "months": {"type": "integer", "minimum": 1, "maximum": 36}
                },
                "required": ["months"],
                "additionalProperties": False,
            },
            "required_tools": {
                "type": "array",
                "items": {"type": "string", "enum": list(PLANNER_TOOLS)},
            },
            "rationale": {"type": "string"},
        },
        "required": [
            "task_type",
            "metric_id",
            "filters",
            "dimensions",
            "time_window",
            "required_tools",
            "rationale",
        ],
        "additionalProperties": False,
    }


def tool_catalog_text() -> str:
    registry = default_registry()
    lines: list[str] = []
    for name in PLANNER_TOOLS:
        tool = registry.get(name)
        lines.append(f"- {name}：{tool.description}")
    return "\n".join(lines)


def planning_prompt(question: str, data_start: str, data_end: str) -> str:
    task_lines = "\n".join(
        f"- {task}（{TASK_LABELS[task]}）：至少需要工具 {list(TASK_MIN_TOOLS[task])}"
        for task in TASK_TYPES
    )
    return f"""用户问题：
{question}

数据范围：{data_start} ~ {data_end}（月度快照，最新月份为 {data_end}）

# 指标目录
{metric_catalog_text(include_caveats=False)}

# 维度与取值
{dimension_catalog_text()}
- customer_cohort（新老客）：仅用于归因，取值为 新增客户 / 存量客户

# 可用工具
{tool_catalog_text()}

# 任务类型与最少工具
{task_lines}

# 规划规则
1. 指标必须是目录中的 metric_id；问题没有明确指标时使用 overdue_rate。
2. 过滤维度与取值必须来自上面的白名单；问题没有提到的过滤条件不要添加。
3. 归因类任务必须包含 attribute_risk_change；综合诊断类任务应组合趋势、异常、归因、客户名单与集中度工具。
4. 只有能够做分子/分母拆解的比率型指标才能做归因；expected_loss / industry_hhi / industry_cr3 不支持归因。
5. time_window.months 表示当期观察窗口，范围 1~36；默认 3 个月。
6. required_tools 必须是可用工具的子集，并满足对应任务类型的最少工具要求。
7. 只输出 JSON。
"""


def plan_json_schema_for_prompt() -> str:
    import json

    return json.dumps(plan_json_schema(), ensure_ascii=False, indent=2)
