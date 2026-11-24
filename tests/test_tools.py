"""十个工具的独立单元测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.config import DB_PATH
from risklens.tools import EvidenceStore, ToolContext, default_registry
from risklens.tools.registry import ToolNotFoundError


@unittest.skipUnless(DB_PATH.exists(), "演示数据库不存在，先运行 python -m risklens build-data")
class TestTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = default_registry()
        cls.context = ToolContext(
            db_path=DB_PATH,
            data_start="2024-11",
            data_end="2026-10",
            evidence=EvidenceStore(),
            task_id="RL-TEST",
        )

    def call(self, name: str, arguments: dict):
        return self.registry.get(name).execute(arguments, self.context)

    def test_registry_has_ten_tools(self) -> None:
        self.assertEqual(len(self.registry), 10)
        for name in (
            "get_metric",
            "query_metric",
            "analyze_trend",
            "detect_anomaly",
            "attribute_risk_change",
            "rank_risky_customers",
            "get_concentration",
            "get_schema",
            "execute_sql",
            "verify_evidence",
        ):
            self.assertTrue(self.registry.has(name), name)

    def test_unregistered_tool_raises(self) -> None:
        with self.assertRaises(ToolNotFoundError):
            self.registry.get("rm_rf")

    def test_get_metric(self) -> None:
        result = self.call("get_metric", {"metric_id": "overdue_rate"})
        self.assertTrue(result.success)
        self.assertEqual(result.data["metric"]["metric_id"], "overdue_rate")
        self.assertTrue(result.evidence_ids)

    def test_get_metric_unknown(self) -> None:
        result = self.call("get_metric", {"metric_id": "nope"})
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "metric_not_found")

    def test_query_metric_scalar(self) -> None:
        result = self.call(
            "query_metric",
            {
                "metric_id": "overdue_rate",
                "filters": {"region": "华东"},
                "start": "2026-08",
                "end": "2026-10",
                "mode": "scalar",
            },
        )
        self.assertTrue(result.success, result.error)
        self.assertGreater(result.data["value"], 0)

    def test_query_metric_group(self) -> None:
        result = self.call(
            "query_metric",
            {
                "metric_id": "loan_amount",
                "start": "2026-08",
                "end": "2026-10",
                "dimensions": ["industry"],
                "mode": "group",
            },
        )
        self.assertTrue(result.success, result.error)
        self.assertEqual(len(result.data["records"]), 6)

    def test_query_metric_expected_loss(self) -> None:
        result = self.call(
            "query_metric",
            {
                "metric_id": "expected_loss",
                "filters": {"region": "华东"},
                "start": "2026-08",
                "end": "2026-10",
                "mode": "scalar",
            },
        )
        self.assertTrue(result.success, result.error)
        data = result.data
        self.assertAlmostEqual(data["expected_loss"], data["pd"] * data["lgd"] * data["ead"], places=4)

    def test_query_metric_hhi(self) -> None:
        result = self.call(
            "query_metric",
            {"metric_id": "industry_hhi", "start": "2026-08", "end": "2026-10", "mode": "scalar"},
        )
        self.assertTrue(result.success, result.error)
        self.assertGreater(result.data["hhi"], 0)
        self.assertGreater(result.data["cr3"], 0)

    def test_analyze_trend(self) -> None:
        result = self.call(
            "analyze_trend",
            {
                "metric_id": "overdue_rate",
                "filters": {"region": "华东"},
                "start": "2025-11",
                "end": "2026-10",
            },
        )
        self.assertTrue(result.success, result.error)
        self.assertEqual(len(result.data["records"]), 12)
        self.assertIn("direction", result.data["summary"])

    def test_detect_anomaly(self) -> None:
        result = self.call(
            "detect_anomaly",
            {
                "metric_id": "overdue_rate",
                "filters": {"region": "华东"},
                "start": "2025-11",
                "end": "2026-10",
            },
        )
        self.assertTrue(result.success, result.error)
        self.assertIn("anomalies", result.data)
        self.assertGreaterEqual(result.data["threshold"], 2.0)

    def test_attribute_risk_change_identity(self) -> None:
        result = self.call(
            "attribute_risk_change",
            {
                "metric_id": "overdue_rate",
                "filters": {"region": "华东"},
                "base_start": "2026-05",
                "base_end": "2026-07",
                "current_start": "2026-08",
                "current_end": "2026-10",
                "dimensions": ["industry", "customer_type", "customer_cohort"],
            },
        )
        self.assertTrue(result.success, result.error)
        for dim, payload in result.data["dimensions"].items():
            effect_sum = sum(
                row["risk_effect"] + row["mix_effect"] + row["interaction"]
                for row in payload["records"]
            )
            self.assertAlmostEqual(effect_sum, payload["total_delta"], places=9, msg=dim)

    def test_rank_risky_customers(self) -> None:
        result = self.call(
            "rank_risky_customers",
            {"filters": {"region": "华东"}, "start": "2026-08", "end": "2026-10", "top_n": 20},
        )
        self.assertTrue(result.success, result.error)
        self.assertEqual(len(result.data["records"]), 20)
        self.assertGreater(result.data["total_overdue"], 0)
        self.assertIn("reason", result.data["records"][0])

    def test_get_concentration(self) -> None:
        result = self.call(
            "get_concentration",
            {
                "filters": {"region": "华东"},
                "start": "2026-08",
                "end": "2026-10",
                "base_start": "2026-05",
                "base_end": "2026-07",
            },
        )
        self.assertTrue(result.success, result.error)
        self.assertGreater(result.data["hhi"], 0)
        self.assertEqual(result.data["dimension"], "industry")

    def test_get_schema(self) -> None:
        result = self.call("get_schema", {"keyword": "风险"})
        self.assertTrue(result.success, result.error)
        self.assertTrue(result.data["tables"])

    def test_execute_sql(self) -> None:
        result = self.call(
            "execute_sql",
            {
                "sql": "SELECT snapshot_month, COUNT(*) AS n FROM v_loan_risk GROUP BY 1 ORDER BY 1",
                "params": [],
            },
        )
        self.assertTrue(result.success, result.error)
        self.assertGreater(result.data["row_count"], 0)

    def test_execute_sql_blocks_write(self) -> None:
        result = self.call("execute_sql", {"sql": "DROP TABLE fact_loan"})
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "permission_denied")

    def test_invalid_filter(self) -> None:
        result = self.call(
            "query_metric",
            {"metric_id": "overdue_rate", "filters": {"region": "火星"}, "start": "2026-08", "end": "2026-10"},
        )
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "tool_failure")

    def test_verify_evidence(self) -> None:
        query = self.call(
            "query_metric",
            {"metric_id": "overdue_rate", "start": "2026-08", "end": "2026-10", "mode": "scalar"},
        )
        evidence_id = query.evidence_ids[0]
        finding = {
            "text": "当期逾期率",
            "kind": "verified_fact",
            "evidence_ids": [evidence_id],
            "claims": [
                {
                    "label": "逾期率",
                    "value": query.data["value"],
                    "evidence_id": evidence_id,
                    "path": "value",
                }
            ],
        }
        result = self.call(
            "verify_evidence",
            {
                "findings": [finding],
                "plan": {
                    "window": {
                        "base_start": "2026-05",
                        "base_end": "2026-07",
                        "current_start": "2026-08",
                        "current_end": "2026-10",
                    }
                },
            },
        )
        self.assertTrue(result.success, result.error)
        self.assertEqual(result.data["status"], "verified")


if __name__ == "__main__":
    unittest.main()
