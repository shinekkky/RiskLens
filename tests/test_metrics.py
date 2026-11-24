"""指标语义层与 Schema 注册表测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.semantic.catalog import (
    CATEGORY_ORDER,
    DIRECTION_LABELS,
    METRICS,
    find_metric,
    get_metric,
    list_metrics,
    metrics_by_category,
)
from risklens.semantic.schema import ALLOWED_TABLES, TABLES


class TestMetricCatalog(unittest.TestCase):
    def test_five_business_categories(self) -> None:
        self.assertEqual(
            set(metrics_by_category()),
            set(CATEGORY_ORDER),
        )
        for category, metrics in metrics_by_category().items():
            self.assertTrue(metrics, f"{category} 没有指标")

    def test_all_metrics_have_required_fields(self) -> None:
        for key, metric in METRICS.items():
            self.assertEqual(key, metric.metric_id)
            self.assertTrue(metric.metric_name)
            self.assertTrue(metric.description)
            self.assertTrue(metric.formula)
            self.assertIn(metric.source, ALLOWED_TABLES)
            self.assertIn(metric.category, CATEGORY_ORDER)
            self.assertIn(metric.direction, DIRECTION_LABELS)
            self.assertIn(metric.time_grain, ("month", "day"))
            self.assertTrue(metric.caveats, f"{key} 缺少口径限制")
            self.assertTrue(metric.dimensions or metric.source == "v_loss_month")

    def test_sql_metrics_have_executable_formula(self) -> None:
        for key, metric in METRICS.items():
            if metric.computation == "sql":
                self.assertTrue(metric.formula_sql, key)

    def test_expected_metric_ids(self) -> None:
        expected = {
            "loan_amount",
            "loan_count",
            "balance_outstanding",
            "overdue_rate",
            "overdue_loan_rate",
            "m1_plus_rate",
            "m3_plus_rate",
            "npl_rate",
            "write_off_rate",
            "net_loss_rate",
            "expected_loss",
            "new_customer_ratio",
            "industry_hhi",
            "industry_cr3",
            "collection_rate",
            "recovery_rate",
            "risk_adjusted_return",
        }
        self.assertEqual(set(METRICS), expected)

    def test_ab_experiment_metrics_removed(self) -> None:
        for key in ("conversion_rate", "refund_rate", "gmv_per_user", "claim_rate"):
            self.assertNotIn(key, METRICS)

    def test_overdue_rate_is_amount_based(self) -> None:
        metric = get_metric("overdue_rate")
        self.assertIn("金额口径", metric.metric_name)
        self.assertIn("overdue_amount", metric.formula_sql)
        self.assertIn("due_amount", metric.formula_sql)
        self.assertTrue(any("金额口径" in caveat for caveat in metric.caveats))
        loan_rate = get_metric("overdue_loan_rate")
        self.assertIn("笔数口径", loan_rate.metric_name)

    def test_m3_plus_defines_observation_point_and_denominator(self) -> None:
        metric = get_metric("m3_plus_rate")
        self.assertIn(">= 90", metric.formula)
        text = " ".join(metric.caveats)
        self.assertIn("月末", text)
        self.assertIn("总在贷余额", text)

    def test_expected_loss_defines_pd_lgd_ead(self) -> None:
        metric = get_metric("expected_loss")
        text = " ".join(metric.caveats)
        for token in ("PD", "LGD", "EAD"):
            self.assertIn(token, text)
        self.assertEqual(metric.computation, "python")

    def test_longest_alias_wins(self) -> None:
        self.assertEqual(find_metric("逾期贷款率是多少").metric_id, "overdue_loan_rate")
        self.assertEqual(find_metric("M3+ 不良率").metric_id, "m3_plus_rate")
        self.assertEqual(find_metric("不良率").metric_id, "npl_rate")
        self.assertEqual(find_metric("客户回收率").metric_id, "recovery_rate")

    def test_dimensions_exist_in_source_view(self) -> None:
        for metric in METRICS.values():
            if not metric.dimensions:
                continue
            source_columns = TABLES[metric.source].column_names
            for dim in metric.dimensions:
                self.assertIn(dim, source_columns, f"{metric.metric_id}.{dim} 不在 {metric.source}")

    def test_list_metrics_returns_json_safe_dicts(self) -> None:
        payload = list_metrics()
        self.assertEqual(len(payload), len(METRICS))
        first = payload[0]
        for field in (
            "metric_id",
            "metric_name",
            "category",
            "description",
            "formula",
            "source_tables",
            "dimensions",
            "time_grain",
            "unit",
            "direction",
            "caveats",
        ):
            self.assertIn(field, first)


class TestSchemaRegistry(unittest.TestCase):
    def test_views_registered(self) -> None:
        for view in ("v_loan", "v_loan_risk", "v_loss_month"):
            self.assertIn(view, ALLOWED_TABLES)

    def test_ab_table_removed(self) -> None:
        self.assertNotIn("ab_assignment", ALLOWED_TABLES)
        self.assertNotIn("fact_claim", ALLOWED_TABLES)

    def test_pii_columns_marked(self) -> None:
        customer = TABLES["dim_customer"]
        self.assertTrue(any(col.pii for col in customer.columns))


if __name__ == "__main__":
    unittest.main()
