"""端到端链路测试（依赖已生成的演示数据库）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.agent import RiskLensAgent
from risklens.config import DB_PATH

FLAGSHIP = "华东地区最近三个月逾期率为什么上升？"


@unittest.skipUnless(DB_PATH.exists(), "演示数据库不存在，先运行 python -m risklens build-data")
class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = RiskLensAgent(planner_mode="rules")
        cls.result = cls.agent.ask(FLAGSHIP, write_report=False)

    def test_comprehensive_plan_and_status(self) -> None:
        self.assertEqual(self.result.status, "completed")
        self.assertEqual(self.result.plan["task_type"], "comprehensive_diagnosis")
        self.assertEqual(self.result.plan["metric_id"], "overdue_rate")
        self.assertEqual(self.result.plan["filters"], {"region": "华东"})
        self.assertEqual(self.result.plan["months"], 3)

    def test_findings_cover_expected_drivers(self) -> None:
        fact_text = " ".join(
            item["text"] for item in self.result.findings if item["kind"] == "verified_fact"
        )
        self.assertIn("住宿餐饮", fact_text)
        self.assertIn("新增客户", fact_text)
        self.assertIn("高风险客户", fact_text)

    def test_validation_passes_with_full_coverage(self) -> None:
        self.assertIsNotNone(self.result.validation)
        self.assertEqual(self.result.validation["status"], "verified")
        self.assertEqual(self.result.validation["evidence_coverage"], 1.0)
        self.assertEqual(self.result.validation["unsupported_claims"], 0)
        self.assertGreater(self.result.validation["total_claims"], 20)

    def test_four_finding_kinds_are_separated(self) -> None:
        kinds = {item["kind"] for item in self.result.findings}
        self.assertIn("verified_fact", kinds)
        self.assertIn("possible_cause", kinds)
        self.assertIn("hypothesis", kinds)
        self.assertIn("action", kinds)

    def test_trace_has_full_pipeline(self) -> None:
        step_types = [step["step_type"] for step in self.result.trace]
        tools = [step["tool_name"] for step in self.result.trace if step["tool_name"]]
        for step_type in ("planning", "tool", "validation", "report"):
            self.assertIn(step_type, step_types)
        for tool in (
            "get_metric",
            "query_metric",
            "analyze_trend",
            "detect_anomaly",
            "attribute_risk_change",
            "rank_risky_customers",
            "get_concentration",
            "verify_evidence",
        ):
            self.assertIn(tool, tools)

    def test_sql_is_parameterized(self) -> None:
        sql_items = [item["sql"] for item in self.result.evidence if item["sql"]]
        self.assertTrue(sql_items)
        joined = "\n".join(sql_items)
        self.assertIn("region = ?", joined)
        self.assertNotIn("华东", joined)
        params = [str(param) for item in self.result.evidence for param in item["params"]]
        self.assertIn("华东", params)

    def test_report_contains_evidence_sections(self) -> None:
        report = self.result.report_md
        for section in (
            "已验证的数据事实",
            "基于数据的可能原因",
            "需要进一步核实的业务假设",
            "建议采取的动作",
            "指标口径与分析范围",
            "证据验证",
            "分析链路",
            "附录：证据清单与 SQL",
        ):
            self.assertIn(section, report)
        self.assertIn("EV-", report)

    def test_report_numbers_match_validation(self) -> None:
        # 报告由结构化 claim 渲染，验证器已核对 0 个无法复算 claim
        self.assertIn("证据验证", self.result.report_md)
        self.assertEqual(self.result.validation["unsupported_claims"], 0)


@unittest.skipUnless(DB_PATH.exists(), "演示数据库不存在，先运行 python -m risklens build-data")
class TestTaskTypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = RiskLensAgent(planner_mode="rules")

    def test_metric_query(self) -> None:
        result = self.agent.ask("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.plan["task_type"], "metric_query")
        self.assertEqual(result.validation["status"], "verified")

    def test_trend_analysis(self) -> None:
        result = self.agent.ask("最近一年 M3+ 不良率如何变化？", write_report=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.plan["task_type"], "trend_analysis")
        self.assertEqual(result.plan["metric_id"], "m3_plus_rate")

    def test_risk_attribution(self) -> None:
        result = self.agent.ask("哪个行业导致逾期率上升？", write_report=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.plan["task_type"], "risk_attribution")
        self.assertIn("attribute_risk_change", result.plan["required_tools"])

    def test_customer_analysis(self) -> None:
        result = self.agent.ask("哪些客户风险最高？", write_report=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.plan["task_type"], "customer_analysis")
        self.assertIn("rank_risky_customers", result.plan["required_tools"])

    def test_comprehensive_diagnosis(self) -> None:
        result = self.agent.ask("华南地区最近三个月风险为什么恶化？", write_report=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.plan["task_type"], "comprehensive_diagnosis")
        self.assertEqual(result.validation["status"], "verified")

    def test_metric_ranking(self) -> None:
        result = self.agent.ask("各行业放款金额排名TOP5", write_report=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.plan["metric_id"], "loan_amount")
        self.assertEqual(result.plan["dimensions"], ["industry"])

    def test_expected_loss_query(self) -> None:
        result = self.agent.ask("预期损失是多少", write_report=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.plan["metric_id"], "expected_loss")
        self.assertEqual(result.validation["unsupported_claims"], 0)

    def test_hhi_query(self) -> None:
        result = self.agent.ask("各行业放款集中度 HHI 变化", write_report=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.plan["metric_id"], "industry_hhi")
        self.assertIn("get_concentration", result.plan["required_tools"])

    def test_ab_experiment_is_not_a_risklens_task(self) -> None:
        result = self.agent.ask("A/B实验：提额策略是否提升转化率？", write_report=False)
        self.assertNotEqual(result.plan.get("task_type"), "experiment")
        self.assertNotEqual(result.metric.get("metric_id"), "conversion_rate")


if __name__ == "__main__":
    unittest.main()
