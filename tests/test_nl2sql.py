"""NL2SQL 解析、生成与安全校验测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.nl2sql.generator import build_query, resolve_window
from risklens.nl2sql.parser import (
    INTENT_ATTRIBUTION,
    INTENT_COMPARE,
    INTENT_CUSTOMER,
    INTENT_OVERVIEW,
    INTENT_RANK,
    INTENT_TREND,
    parse_question,
)
from risklens.nl2sql.validator import SQLValidationError, validate_sql

DATA_END = "2026-10"
DATA_START = "2024-11"


class TestParser(unittest.TestCase):
    def test_attribution_question(self) -> None:
        spec = parse_question("华东地区最近三个月逾期率为什么上升？", DATA_END)
        self.assertEqual(spec.intent, INTENT_ATTRIBUTION)
        self.assertEqual(spec.metric_key, "overdue_rate")
        self.assertEqual(spec.filters.get("region"), "华东")
        self.assertEqual(spec.months, 3)
        self.assertIn("industry", spec.dimensions)
        self.assertIn("customer_type", spec.dimensions)

    def test_rank_question(self) -> None:
        spec = parse_question("各行业放款金额排名TOP5", DATA_END)
        self.assertEqual(spec.intent, INTENT_RANK)
        self.assertEqual(spec.metric_key, "loan_amount")
        self.assertEqual(spec.dimensions, ["industry"])
        self.assertEqual(spec.top_n, 5)

    def test_chinese_numeral_top_n(self) -> None:
        spec = parse_question("各行业放款金额排名前五", DATA_END)
        self.assertEqual(spec.top_n, 5)

    def test_compare_question(self) -> None:
        spec = parse_question("新客和老客的逾期率对比", DATA_END)
        self.assertEqual(spec.intent, INTENT_COMPARE)
        self.assertEqual(spec.dimensions, ["customer_type"])
        self.assertNotIn("customer_type", spec.filters)

    def test_customer_question(self) -> None:
        spec = parse_question("哪些客户风险最高？", DATA_END)
        self.assertEqual(spec.intent, INTENT_CUSTOMER)
        self.assertEqual(spec.metric_key, "overdue_rate")

    def test_metric_lookup_question(self) -> None:
        spec = parse_question("最近三个月逾期率是多少？", DATA_END)
        self.assertEqual(spec.intent, INTENT_OVERVIEW)
        self.assertEqual(spec.months, 3)

    def test_trend_window(self) -> None:
        spec = parse_question("最近一年逾期率趋势", DATA_END)
        self.assertEqual(spec.intent, INTENT_TREND)
        self.assertEqual(spec.months, 12)

    def test_chinese_month_window(self) -> None:
        spec = parse_question("最近十二个月逾期率趋势", DATA_END)
        self.assertEqual(spec.months, 12)

    def test_metric_detection(self) -> None:
        self.assertEqual(parse_question("M3+ 不良率趋势", DATA_END).metric_key, "m3_plus_rate")
        self.assertEqual(parse_question("核销率趋势", DATA_END).metric_key, "write_off_rate")
        self.assertEqual(parse_question("预期损失是多少", DATA_END).metric_key, "expected_loss")
        self.assertEqual(parse_question("行业集中度 HHI 变化", DATA_END).metric_key, "industry_hhi")

    def test_unsupported_dimension_is_dropped(self) -> None:
        spec = parse_question("各行业 HHI 变化", DATA_END)
        self.assertNotIn("industry", spec.dimensions)
        self.assertTrue(spec.notes)


class TestGenerator(unittest.TestCase):
    def test_trend_sql(self) -> None:
        spec = parse_question("最近一年逾期率趋势", DATA_END)
        plan = build_query(spec, DATA_END, DATA_START)
        self.assertIn("GROUP BY 1", plan.sql)
        self.assertIn("v_loan_risk", plan.sql)
        self.assertEqual(plan.params[0], "2025-11")

    def test_rank_sql_has_limit(self) -> None:
        spec = parse_question("各行业放款金额排名TOP5", DATA_END)
        plan = build_query(spec, DATA_END, DATA_START)
        self.assertIn("LIMIT 5", plan.sql)
        self.assertIn("industry", plan.sql)

    def test_loss_metric_sql_uses_loss_view(self) -> None:
        spec = parse_question("最近一年核销率趋势", DATA_END)
        plan = build_query(spec, DATA_END, DATA_START)
        self.assertIn("v_loss_month", plan.sql)
        self.assertIn("write_off_amount", plan.sql)

    def test_filters_are_parameterized(self) -> None:
        spec = parse_question("华东地区最近三个月逾期率为什么上升", DATA_END)
        plan = build_query(spec, DATA_END, DATA_START)
        self.assertIn("region = ?", plan.sql)
        self.assertIn("华东", plan.params)
        self.assertNotIn("华东", plan.sql)

    def test_resolve_window_clamps_to_data(self) -> None:
        spec = parse_question("最近36个月逾期率趋势", DATA_END)
        start, end = resolve_window(spec, DATA_END, DATA_START)
        self.assertEqual(start, DATA_START)
        self.assertEqual(end, DATA_END)


class TestValidator(unittest.TestCase):
    def test_select_passes(self) -> None:
        report = validate_sql("SELECT snapshot_month, SUM(due_amount) FROM v_loan_risk GROUP BY 1")
        self.assertIn("v_loan_risk", report.tables)
        self.assertIn("LIMIT", report.guarded_sql)

    def test_drop_blocked(self) -> None:
        with self.assertRaises(SQLValidationError):
            validate_sql("DROP TABLE fact_loan")

    def test_multiple_statements_blocked(self) -> None:
        with self.assertRaises(SQLValidationError):
            validate_sql("SELECT * FROM v_loan; DELETE FROM fact_loan")

    def test_write_blocked(self) -> None:
        with self.assertRaises(SQLValidationError):
            validate_sql("UPDATE fact_loan SET amount = 0")

    def test_unknown_table_blocked(self) -> None:
        with self.assertRaises(SQLValidationError):
            validate_sql("SELECT * FROM secret_table")

    def test_pragma_blocked(self) -> None:
        with self.assertRaises(SQLValidationError):
            validate_sql("PRAGMA writable_schema = 1")

    def test_comment_is_stripped(self) -> None:
        report = validate_sql("SELECT * FROM v_loan -- ; DROP TABLE fact_loan")
        self.assertNotIn("DROP", report.sql.upper())
        self.assertIn("v_loan", report.tables)

    def test_ab_table_blocked(self) -> None:
        with self.assertRaises(SQLValidationError):
            validate_sql("SELECT * FROM ab_assignment")


if __name__ == "__main__":
    unittest.main()
