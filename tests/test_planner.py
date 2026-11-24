"""Planner 与计划校验测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.agent.planner import (
    LLMPlanner,
    PlanValidationError,
    Planner,
    PlanValidator,
    RuleBasedPlanner,
)
from risklens.agent.prompts import (
    TASK_ATTRIBUTION,
    TASK_COMPREHENSIVE,
    TASK_CUSTOMER,
    TASK_METRIC_QUERY,
    TASK_MIN_TOOLS,
    TASK_TREND,
    plan_json_schema,
)

DATA_START = "2024-11"
DATA_END = "2026-10"


class TestRulePlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.planner = RuleBasedPlanner()

    def plan(self, question: str):
        return self.planner.plan(question, DATA_START, DATA_END)

    def test_five_task_types(self) -> None:
        cases = {
            "最近三个月逾期率是多少？": TASK_METRIC_QUERY,
            "最近一年 M3+ 不良率如何变化？": TASK_TREND,
            "哪个行业导致逾期率上升？": TASK_ATTRIBUTION,
            "哪些客户风险最高？": TASK_CUSTOMER,
            "华东地区最近三个月逾期率为什么上升？": TASK_COMPREHENSIVE,
        }
        for question, expected in cases.items():
            plan = self.plan(question)
            self.assertEqual(plan.task_type, expected, question)
            for tool in TASK_MIN_TOOLS[expected]:
                self.assertIn(tool, plan.required_tools, f"{question} 缺少 {tool}")

    def test_filters_and_windows(self) -> None:
        plan = self.plan("华东地区最近三个月逾期率为什么上升？")
        self.assertEqual(plan.filters, {"region": "华东"})
        self.assertEqual(plan.months, 3)
        self.assertIn("industry", plan.dimensions)
        self.assertIn("customer_cohort", plan.dimensions)

    def test_python_metric_downgrades_trend(self) -> None:
        plan = self.plan("最近三个月预期损失趋势")
        self.assertEqual(plan.task_type, TASK_METRIC_QUERY)
        self.assertNotIn("analyze_trend", plan.required_tools)

    def test_hhi_uses_concentration_tool(self) -> None:
        plan = self.plan("各行业放款集中度 HHI 变化")
        self.assertEqual(plan.task_type, TASK_METRIC_QUERY)
        self.assertIn("get_concentration", plan.required_tools)

    def test_plan_is_valid(self) -> None:
        validator = PlanValidator()
        plan = self.plan("华东地区最近三个月逾期率为什么上升？")
        validated = validator.validate(plan.to_dict(), planner="rules")
        self.assertEqual(validated.task_type, plan.task_type)


class TestPlanValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = PlanValidator()
        self.base = {
            "task_type": TASK_METRIC_QUERY,
            "metric_id": "overdue_rate",
            "filters": [],
            "dimensions": [],
            "time_window": {"months": 3},
            "required_tools": list(TASK_MIN_TOOLS[TASK_METRIC_QUERY]),
            "rationale": "test",
        }

    def test_base_plan_passes(self) -> None:
        plan = self.validator.validate(self.base)
        self.assertEqual(plan.metric_id, "overdue_rate")

    def test_unknown_metric_rejected(self) -> None:
        payload = dict(self.base, metric_id="profit")
        with self.assertRaises(PlanValidationError):
            self.validator.validate(payload)

    def test_invalid_dimension_rejected(self) -> None:
        payload = dict(self.base, dimensions=["product"])
        with self.assertRaises(PlanValidationError):
            self.validator.validate(payload)

    def test_invalid_filter_value_rejected(self) -> None:
        payload = dict(self.base, filters=[{"dimension": "region", "value": "火星"}])
        with self.assertRaises(PlanValidationError):
            self.validator.validate(payload)

    def test_missing_tools_rejected(self) -> None:
        payload = dict(self.base, required_tools=["get_metric"])
        with self.assertRaises(PlanValidationError):
            self.validator.validate(payload)

    def test_execute_sql_not_allowed_for_planner(self) -> None:
        payload = dict(
            self.base,
            required_tools=list(TASK_MIN_TOOLS[TASK_METRIC_QUERY]) + ["execute_sql"],
        )
        with self.assertRaises(PlanValidationError):
            self.validator.validate(payload)

    def test_month_range_rejected(self) -> None:
        payload = dict(self.base, time_window={"months": 99})
        with self.assertRaises(PlanValidationError):
            self.validator.validate(payload)

    def test_attribution_with_expected_loss_rejected(self) -> None:
        payload = dict(
            self.base,
            task_type=TASK_ATTRIBUTION,
            metric_id="expected_loss",
            required_tools=list(TASK_MIN_TOOLS[TASK_ATTRIBUTION]),
        )
        with self.assertRaises(PlanValidationError):
            self.validator.validate(payload)


class TestPlanSchemaAndLLM(unittest.TestCase):
    def test_schema_is_closed_and_bounded(self) -> None:
        schema = plan_json_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertIn("task_type", schema["required"])
        self.assertIn("overdue_rate", schema["properties"]["metric_id"]["enum"])
        self.assertEqual(schema["properties"]["time_window"]["properties"]["months"]["maximum"], 36)

    def test_llm_planner_disabled(self) -> None:
        planner = LLMPlanner(mode="off")
        self.assertFalse(planner.available())

    def test_auto_falls_back_to_rules(self) -> None:
        planner = Planner(mode="auto")
        planner.llm.available = lambda: False  # type: ignore[assignment]
        plan = planner.plan("最近三个月逾期率是多少？", DATA_START, DATA_END)
        self.assertEqual(plan.planner, "rules")


if __name__ == "__main__":
    unittest.main()
