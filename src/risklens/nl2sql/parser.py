"""自然语言问题解析：识别分析意图、指标、维度、过滤条件与时间窗口。

这是规则 Planner 的前置解析器；LLM Planner 也复用它做结果校验与兜底。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..semantic.catalog import DIM_VALUES, METRICS, Metric, find_metric

# 分析意图
INTENT_TREND = "trend"
INTENT_RANK = "rank"
INTENT_COMPARE = "compare"
INTENT_ANOMALY = "anomaly"
INTENT_ATTRIBUTION = "attribution"
INTENT_CUSTOMER = "customer"
INTENT_OVERVIEW = "overview"

INTENT_LABELS = {
    INTENT_TREND: "趋势分析",
    INTENT_RANK: "排名分析",
    INTENT_COMPARE: "多维对比",
    INTENT_ANOMALY: "异常诊断",
    INTENT_ATTRIBUTION: "归因分析",
    INTENT_CUSTOMER: "客户风险分析",
    INTENT_OVERVIEW: "指标查询",
}

DIM_KEYWORDS = {
    "地区": "region",
    "区域": "region",
    "行业": "industry",
    "客户类型": "customer_type",
    "客群": "customer_type",
    "渠道": "channel",
    "信用评级": "credit_rating",
    "评级": "credit_rating",
}

DEFAULT_DIMENSIONS = {
    INTENT_RANK: ["industry"],
    INTENT_COMPARE: ["customer_type"],
    INTENT_ATTRIBUTION: ["industry", "customer_type"],
    INTENT_ANOMALY: ["industry", "customer_type"],
}

MONTH_PATTERN = re.compile(r"(?:最近|近|过去)\s*(\d+|[一二三四五六七八九十]+)\s*个?月")
YEAR_PATTERN = re.compile(r"(20\d{2})\s*年")
TOP_PATTERN = re.compile(r"(?:top|前)\s*(\d+|[一二三四五六七八九十]+)", re.IGNORECASE)
GROUP_PATTERN = re.compile(
    r"(?:按|分|各|不同|从)\s*(地区|区域|行业|客户类型|客群|渠道|信用评级|评级)"
)
DIM_CONTEXT_PATTERN = re.compile(r"(地区|区域|行业|客户类型|客群|渠道|评级)\s*(?:维度|层面|分布|结构)")

_CN_DIGITS = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def _to_int(text: str) -> int:
    """把阿拉伯数字或常见中文数字转成整数（支持 1~99）。"""
    text = text.strip()
    if text.isdigit():
        return int(text)
    if text == "十":
        return 10
    if "十" in text:
        left, _, right = text.partition("十")
        tens = _CN_DIGITS.get(left, 1) if left else 1
        ones = _CN_DIGITS.get(right, 0) if right else 0
        return tens * 10 + ones
    return _CN_DIGITS.get(text, 3)


@dataclass
class QuerySpec:
    question: str
    intent: str
    metric_key: str
    dimensions: List[str] = field(default_factory=list)
    filters: Dict[str, str] = field(default_factory=dict)
    months: int = 3
    top_n: int = 10
    start_month: Optional[str] = None
    end_month: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "intent": self.intent,
            "intent_label": INTENT_LABELS.get(self.intent, self.intent),
            "metric_key": self.metric_key,
            "dimensions": self.dimensions,
            "filters": self.filters,
            "months": self.months,
            "top_n": self.top_n,
            "start_month": self.start_month,
            "end_month": self.end_month,
            "notes": self.notes,
        }


def _detect_intent(text: str) -> str:
    if any(k in text for k in ("客户名单", "哪些客户", "哪类客户", "客户风险", "高风险客户", "重点客户", "客户最")):
        return INTENT_CUSTOMER
    if any(k in text for k in ("为什么", "原因", "归因", "贡献", "驱动", "导致", "恶化")):
        return INTENT_ATTRIBUTION
    if any(k in text for k in ("异常", "预警", "诊断", "突增", "骤升", "波动")):
        return INTENT_ANOMALY
    if any(k in text for k in ("排名", "最高", "最低", "哪些", "top", "前几", "排行")):
        return INTENT_RANK
    if any(k in text for k in ("对比", "差异", "比较", "vs")):
        return INTENT_COMPARE
    if any(k in text for k in ("趋势", "走势", "变化", "如何变")):
        return INTENT_TREND
    if any(k in text for k in ("是多少", "多少", "当前", "现在", "多少了")):
        return INTENT_OVERVIEW
    if "最近" in text or "近" in text:
        return INTENT_TREND
    return INTENT_OVERVIEW


def _detect_metric(text: str, intent: str) -> Metric:
    metric = find_metric(text)
    if metric is not None:
        return metric
    if intent == INTENT_RANK and ("放款" in text or "贷款" in text):
        return METRICS["loan_amount"]
    if "集中" in text:
        return METRICS["industry_hhi"]
    if "客户" in text and intent == INTENT_CUSTOMER:
        return METRICS["overdue_rate"]
    return METRICS["overdue_rate"]


def _detect_dimensions(text: str, intent: str) -> List[str]:
    dims: List[str] = []
    for match in GROUP_PATTERN.findall(text):
        dims.append(DIM_KEYWORDS[match])
    for match in DIM_CONTEXT_PATTERN.findall(text):
        dims.append(DIM_KEYWORDS[match])
    # “哪些行业/哪类客户”这类问法
    if "哪些行业" in text or "什么行业" in text or "哪个行业" in text:
        dims.append("industry")
    if "哪类客户" in text or "什么客户" in text or "哪些客户" in text:
        dims.append("customer_type")
    if "哪些地区" in text or "什么地区" in text or "哪个地区" in text:
        dims.append("region")

    if intent == INTENT_CUSTOMER:
        # 客户分析输出的是客户名单，不按维度聚合
        return []

    if not dims:
        dims = list(DEFAULT_DIMENSIONS.get(intent, []))

    # 去重且保序
    seen = set()
    return [d for d in dims if not (d in seen or seen.add(d))]


def _detect_filters(text: str) -> Dict[str, str]:
    filters: Dict[str, str] = {}
    for dim, values in DIM_VALUES.items():
        if dim == "credit_rating":
            match = re.search(r"([ABCD])\s*级", text)
            if match:
                filters[dim] = match.group(1)
            continue
        for value in values:
            if value in text:
                filters[dim] = value
                break
    return filters


def _detect_window(text: str, intent: str, end_month: str) -> tuple[int, Optional[str], Optional[str]]:
    match = MONTH_PATTERN.search(text)
    if match:
        return max(1, min(_to_int(match.group(1)), 36)), None, None

    if "半年" in text:
        return 6, None, None
    if "本季度" in text or "一季度" in text or "上一季度" in text:
        return 3, None, None

    year_match = YEAR_PATTERN.search(text)
    if year_match:
        year = int(year_match.group(1))
        return 12, f"{year}-01", f"{year}-12"

    if "今年" in text:
        return 0, f"{end_month[:4]}-01", end_month
    if "去年" in text:
        year = int(end_month[:4]) - 1
        return 12, f"{year}-01", f"{year}-12"

    return (12 if intent == INTENT_TREND else 3), None, None


def parse_question(question: str, end_month: str) -> QuerySpec:
    text = question.strip()
    if not text:
        raise ValueError("问题不能为空")

    intent = _detect_intent(text)
    metric = _detect_metric(text, intent)
    dimensions = _detect_dimensions(text, intent)
    filters = _detect_filters(text)
    months, start_month, end_month_override = _detect_window(text, intent, end_month)

    # 对比类问题（如「新客和老客的逾期率对比」）不应把其中一个取值当过滤条件
    if intent == INTENT_COMPARE:
        for dim, values in DIM_VALUES.items():
            present = [value for value in values if value in text]
            if len(present) > 1:
                filters.pop(dim, None)

    notes: List[str] = []
    # 指标不支持的维度需要降级
    unsupported = [d for d in dimensions if d not in metric.dimensions]
    if unsupported:
        notes.append(
            f"指标「{metric.metric_name}」不支持维度 {unsupported}，已自动降级。"
        )
        dimensions = [d for d in dimensions if d in metric.dimensions]

    top_match = TOP_PATTERN.search(text)
    top_n = _to_int(top_match.group(1)) if top_match else 10
    top_n = max(1, min(top_n, 50))

    return QuerySpec(
        question=text,
        intent=intent,
        metric_key=metric.metric_id,
        dimensions=dimensions,
        filters=filters,
        months=months,
        top_n=top_n,
        start_month=start_month,
        end_month=end_month_override,
        notes=notes,
    )
