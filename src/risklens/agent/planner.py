"""Agent Planner：把自然语言问题转换为统一的 AnalysisPlan。

两种规划器：
- LLMPlanner：理解开放域问题，输出受 JSON Schema 约束的计划；
- RuleBasedPlanner：规则兜底，保证无 API Key 时系统仍可复现运行。

两者输出同一个 AnalysisPlan，且都必须通过 PlanValidator 的白名单校验。
"""
from __future__ import annotations

import importlib.util
import json
import os
from typing import Optional

from ..config import LLM_ENABLED, LLM_MODEL, LLM_TIMEOUT_SECONDS
from ..nl2sql.parser import (
    INTENT_ANOMALY,
    INTENT_ATTRIBUTION,
    INTENT_COMPARE,
    INTENT_CUSTOMER,
    INTENT_OVERVIEW,
    INTENT_RANK,
    INTENT_TREND,
    parse_question,
)
from ..semantic.catalog import DIM_VALUES, METRICS, RATE_COMPONENTS
from .prompts import (
    PLANNER_TOOLS,
    SYSTEM_PROMPT,
    TASK_ATTRIBUTION,
    TASK_COMPREHENSIVE,
    TASK_CUSTOMER,
    TASK_LABELS,
    TASK_METRIC_QUERY,
    TASK_MIN_TOOLS,
    TASK_TREND,
    TASK_TYPES,
    plan_json_schema,
    planning_prompt,
)
from .state import AnalysisPlan, apply_plan_metric


class PlanValidationError(ValueError):
    pass


class PlannerUnavailable(RuntimeError):
    pass


def _normalize_filters(filters) -> dict:
    if isinstance(filters, dict):
        return dict(filters)
    result: dict = {}
    for item in filters or []:
        if not isinstance(item, dict):
            raise PlanValidationError("filters 必须是对象数组")
        dimension = item.get("dimension")
        value = item.get("value")
        if dimension in result:
            raise PlanValidationError(f"过滤维度重复：{dimension}")
        result[dimension] = value
    return result


class PlanValidator:
    """字段、指标、维度、时间范围与工具白名单校验。"""

    def __init__(self, registry=None):
        from ..tools import default_registry

        self.registry = registry or default_registry()

    def validate(self, payload: dict, planner: str = "llm") -> AnalysisPlan:
        if not isinstance(payload, dict):
            raise PlanValidationError("计划必须是 JSON 对象")

        task_type = payload.get("task_type")
        if task_type not in TASK_TYPES:
            raise PlanValidationError(f"不支持的任务类型：{task_type}")

        metric_id = payload.get("metric_id")
        if metric_id not in METRICS:
            raise PlanValidationError(f"未定义的指标：{metric_id}")
        metric = METRICS[metric_id]

        filters = _normalize_filters(payload.get("filters"))
        for dimension, value in filters.items():
            if dimension not in DIM_VALUES:
                raise PlanValidationError(f"不支持的过滤维度：{dimension}")
            if value not in DIM_VALUES[dimension]:
                raise PlanValidationError(f"维度 {dimension} 不支持取值：{value}")
            if dimension not in metric.dimensions:
                raise PlanValidationError(
                    f"指标 {metric_id} 不支持过滤维度：{dimension}"
                )

        dimensions = list(payload.get("dimensions") or [])
        for dimension in dimensions:
            if dimension == "customer_cohort":
                if metric_id not in RATE_COMPONENTS:
                    raise PlanValidationError(
                        f"指标 {metric_id} 不支持新老客归因"
                    )
                continue
            if dimension not in DIM_VALUES:
                raise PlanValidationError(f"不支持的维度：{dimension}")
            if dimension not in metric.dimensions:
                raise PlanValidationError(
                    f"指标 {metric_id} 不支持维度：{dimension}"
                )

        time_window = payload.get("time_window") or {}
        months = int(time_window.get("months", 3))
        if not 1 <= months <= 36:
            raise PlanValidationError(f"时间窗口必须在 1~36 个月之间：{months}")

        required_tools = list(payload.get("required_tools") or [])
        for tool in required_tools:
            if tool not in PLANNER_TOOLS:
                raise PlanValidationError(f"Planner 不能调用工具：{tool}")
            if not self.registry.has(tool):
                raise PlanValidationError(f"工具未注册：{tool}")
        missing = [tool for tool in TASK_MIN_TOOLS[task_type] if tool not in required_tools]
        if missing:
            raise PlanValidationError(
                f"任务 {task_type} 缺少必要工具：{missing}"
            )

        if task_type in (TASK_ATTRIBUTION, TASK_COMPREHENSIVE) and metric_id not in RATE_COMPONENTS:
            raise PlanValidationError(
                f"指标 {metric_id} 不支持比率归因，不能执行 {task_type}"
            )
        if task_type == TASK_COMPREHENSIVE and metric.computation == "python":
            raise PlanValidationError(f"指标 {metric_id} 不支持综合诊断")
        if any(tool in required_tools for tool in ("analyze_trend", "detect_anomaly")) and metric.computation == "python":
            raise PlanValidationError(f"指标 {metric_id} 不支持时间序列分析")

        plan = AnalysisPlan(
            task_type=task_type,
            metric_id=metric_id,
            filters=filters,
            dimensions=_dedupe(dimensions),
            months=months,
            required_tools=_dedupe(required_tools),
            rationale=str(payload.get("rationale", ""))[:1000],
            planner=planner,
            start_month=payload.get("start_month"),
            end_month=payload.get("end_month"),
        )
        apply_plan_metric(plan)
        return plan


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    return [item for item in items if not (item in seen or seen.add(item))]


class RuleBasedPlanner:
    """规则 Planner：复用 NL2SQL 解析器，生成任务计划。"""

    def __init__(self):
        self.validator = PlanValidator()

    def plan(
        self,
        question: str,
        data_start: str,
        data_end: str,
        *,
        timeout: float | None = None,
    ) -> AnalysisPlan:
        # 规则规划是纯本地计算；``timeout`` 仅为与 LLM Planner 保持统一协议
        spec = parse_question(question, data_end)
        metric = METRICS[spec.metric_key]

        if spec.intent == INTENT_CUSTOMER:
            task_type = TASK_CUSTOMER
        elif spec.intent == INTENT_TREND:
            task_type = TASK_TREND
        elif spec.intent in (INTENT_RANK, INTENT_COMPARE, INTENT_OVERVIEW):
            task_type = TASK_METRIC_QUERY
        elif spec.intent in (INTENT_ATTRIBUTION, INTENT_ANOMALY):
            complex_question = (
                bool(spec.filters)
                or len(spec.dimensions) >= 2
                or any(word in question for word in ("综合", "全面", "恶化", "为什么", "风险"))
            )
            task_type = TASK_COMPREHENSIVE if complex_question else TASK_ATTRIBUTION
        else:
            task_type = TASK_METRIC_QUERY

        # 不支持归因的指标自动降级
        if task_type in (TASK_ATTRIBUTION, TASK_COMPREHENSIVE) and metric.metric_id not in RATE_COMPONENTS:
            task_type = TASK_TREND if metric.computation != "python" else TASK_METRIC_QUERY
        if task_type == TASK_TREND and metric.computation == "python":
            task_type = TASK_METRIC_QUERY
        if task_type == TASK_COMPREHENSIVE and metric.computation == "python":
            task_type = TASK_METRIC_QUERY

        dimensions = list(spec.dimensions)
        if task_type in (TASK_ATTRIBUTION, TASK_COMPREHENSIVE):
            dimensions = _dedupe(
                dimensions + ["industry", "customer_type", "customer_cohort"]
            )
            dimensions = [
                dim
                for dim in dimensions
                if dim == "customer_cohort" or dim in metric.dimensions
            ]
        elif task_type in (TASK_TREND, TASK_CUSTOMER):
            dimensions = []

        required_tools = list(TASK_MIN_TOOLS[task_type])
        if metric.computation == "python" and metric.metric_id in ("industry_hhi", "industry_cr3"):
            required_tools = ["get_metric", "query_metric", "get_concentration", "verify_evidence"]
        if task_type == TASK_METRIC_QUERY and dimensions and "get_concentration" in required_tools:
            required_tools = [
                tool for tool in required_tools if tool != "get_concentration"
            ]

        payload = {
            "task_type": task_type,
            "metric_id": metric.metric_id,
            "filters": [
                {"dimension": key, "value": value}
                for key, value in spec.filters.items()
                if key in metric.dimensions
            ],
            "dimensions": dimensions,
            "time_window": {"months": spec.months},
            "required_tools": required_tools,
            "rationale": (
                f"规则解析：意图={spec.intent}，指标={metric.metric_name}，"
                f"维度={dimensions or ['时间']}，窗口={spec.months} 个月"
            ),
        }
        return self.validator.validate(payload, planner="rules")


class LLMPlanner:
    """基于 Anthropic Messages API 的结构化规划器。"""

    def __init__(self, model: str = LLM_MODEL, mode: str = LLM_ENABLED):
        self.model = model
        self.mode = mode
        self.last_error: Optional[str] = None
        self.validator = PlanValidator()

    def available(self) -> bool:
        if self.mode == "off":
            return False
        if importlib.util.find_spec("anthropic") is None:
            return False
        if self.mode == "on":
            return True
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def plan(
        self,
        question: str,
        data_start: str,
        data_end: str,
        *,
        timeout: float | None = None,
    ) -> AnalysisPlan:
        if not self.available():
            raise PlannerUnavailable(
                "LLM Planner 不可用：未安装 anthropic SDK，或未配置 ANTHROPIC_API_KEY；"
                "可设置 RISKLENS_LLM_ENABLED=auto 使用规则 Planner。"
            )
        if timeout is not None and timeout <= 0:
            raise PlannerUnavailable("请求截止时间已耗尽，未发起规划请求")
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - 可选依赖
            raise PlannerUnavailable("未安装 anthropic SDK") from exc

        # 计划调用只使用「单次配置」与「请求剩余时间」的较小值；
        # 关闭 SDK 自动重试，重试预算统一由 Runtime 控制。
        call_timeout = (
            min(LLM_TIMEOUT_SECONDS, float(timeout))
            if timeout is not None
            else LLM_TIMEOUT_SECONDS
        )
        client = anthropic.Anthropic()
        kwargs = {
            "model": self.model,
            "max_tokens": 4000,
            "system": SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": planning_prompt(question, data_start, data_end)
                    + "\n\n# 输出 JSON Schema\n"
                    + json.dumps(plan_json_schema(), ensure_ascii=False, indent=2),
                }
            ],
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": plan_json_schema(),
                }
            },
        }
        try:
            response = client.with_options(
                timeout=call_timeout, max_retries=0
            ).messages.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise PlannerUnavailable(self.last_error) from exc

        if getattr(response, "stop_reason", None) == "refusal":
            self.last_error = "LLM 拒绝了规划请求"
            raise PlannerUnavailable(self.last_error)

        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            self.last_error = f"LLM 返回内容不是合法 JSON：{exc}"
            raise PlannerUnavailable(self.last_error) from exc

        try:
            return self.validator.validate(payload, planner="llm")
        except PlanValidationError as exc:
            self.last_error = f"LLM 计划未通过校验：{exc}"
            raise PlannerUnavailable(self.last_error) from exc


class Planner:
    """统一入口：auto 模式优先 LLM，失败时回退规则。"""

    def __init__(self, mode: str = LLM_ENABLED):
        self.mode = mode
        self.rules = RuleBasedPlanner()
        self.llm = LLMPlanner(mode=mode)
        self.last_planner = "rules"
        self.last_fallback_reason: Optional[str] = None

    def plan(
        self,
        question: str,
        data_start: str,
        data_end: str,
        *,
        timeout: float | None = None,
    ) -> AnalysisPlan:
        if self.mode in ("auto", "on", "llm"):
            if self.llm.available():
                try:
                    plan = self.llm.plan(question, data_start, data_end, timeout=timeout)
                    self.last_planner = "llm"
                    self.last_fallback_reason = None
                    return plan
                except PlannerUnavailable as exc:
                    self.last_fallback_reason = str(exc)
                    if self.mode in ("on", "llm"):
                        raise
            elif self.mode in ("on", "llm"):
                raise PlannerUnavailable(
                    "LLM Planner 不可用：请安装 anthropic 并配置 ANTHROPIC_API_KEY，"
                    "或使用 --planner rules"
                )
        plan = self.rules.plan(question, data_start, data_end)
        self.last_planner = "rules"
        return plan


def task_label(task_type: str) -> str:
    return TASK_LABELS.get(task_type, task_type)
