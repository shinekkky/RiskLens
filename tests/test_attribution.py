"""归因分解与集中度测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.analysis.attribution import (
    amount_contribution,
    decompose_by_customer_group,
    decompose_rate_change,
    top_risk_customers,
)
from risklens.analysis.concentration import concentration_summary, cr_n, hhi


class TestRateDecomposition(unittest.TestCase):
    def setUp(self) -> None:
        self.base = pd.DataFrame(
            {"industry": ["A", "B"], "num": [10.0, 30.0], "den": [100.0, 300.0]}
        )
        self.current = pd.DataFrame(
            {"industry": ["A", "B"], "num": [40.0, 30.0], "den": [200.0, 300.0]}
        )

    def test_effects_sum_to_total_delta(self) -> None:
        result = decompose_rate_change(self.base, self.current, "industry")
        effect_sum = (result["risk_effect"] + result["mix_effect"] + result["interaction"]).sum()
        self.assertAlmostEqual(effect_sum, result.attrs["total_delta"], places=10)
        self.assertAlmostEqual(result.attrs["total_base_rate"], 0.10, places=10)
        self.assertAlmostEqual(result.attrs["total_current_rate"], 0.14, places=10)

    def test_risk_and_mix_effects_direction(self) -> None:
        result = decompose_rate_change(self.base, self.current, "industry")
        row_a = result[result["industry"] == "A"].iloc[0]
        self.assertGreater(row_a["risk_effect"], 0)
        self.assertGreater(row_a["mix_effect"], 0)
        self.assertAlmostEqual(row_a["risk_effect"], 0.025, places=10)

    def test_new_vs_existing_collapse(self) -> None:
        base = pd.DataFrame(
            {"customer_type": ["新客", "老客", "复贷"], "num": [20.0, 10.0, 10.0], "den": [100.0, 200.0, 100.0]}
        )
        current = pd.DataFrame(
            {"customer_type": ["新客", "老客", "复贷"], "num": [40.0, 10.0, 10.0], "den": [200.0, 200.0, 100.0]}
        )
        result = decompose_by_customer_group(base, current)
        self.assertEqual(set(result["customer_type"]), {"新增客户", "存量客户"})

    def test_amount_contribution_shares(self) -> None:
        base = pd.DataFrame({"industry": ["A", "B"], "overdue_amount": [100.0, 300.0]})
        current = pd.DataFrame({"industry": ["A", "B"], "overdue_amount": [300.0, 300.0]})
        result = amount_contribution(base, current, "industry")
        self.assertAlmostEqual(result["contribution_share"].sum(), 1.0)
        self.assertAlmostEqual(
            result.loc[result["industry"] == "A", "contribution_share"].iloc[0], 1.0
        )


class TestConcentration(unittest.TestCase):
    def test_hhi_extremes(self) -> None:
        self.assertAlmostEqual(hhi([0.25, 0.25, 0.25, 0.25]), 2500.0)
        self.assertAlmostEqual(hhi([1.0, 0.0, 0.0]), 10000.0)

    def test_cr3(self) -> None:
        self.assertAlmostEqual(cr_n([0.4, 0.3, 0.2, 0.1], 3), 0.9)

    def test_summary_delta(self) -> None:
        current = pd.DataFrame({"dimension": ["A", "B"], "amount": [60.0, 40.0]})
        base = pd.DataFrame({"dimension": ["A", "B"], "amount": [50.0, 50.0]})
        summary = concentration_summary(current, base)
        self.assertGreater(summary["hhi"], 0)
        self.assertAlmostEqual(summary["delta_hhi"], summary["hhi"] - summary["base_hhi"])
        self.assertAlmostEqual(summary["top_share"], 0.6)


class TestCustomerList(unittest.TestCase):
    def test_reason_tags(self) -> None:
        customers = pd.DataFrame(
            {
                "customer_id": ["C1", "C2"],
                "industry": ["住宿餐饮", "制造业"],
                "region": ["华东", "华南"],
                "customer_type": ["新客", "老客"],
                "credit_rating": ["D", "A"],
                "balance": [100_000.0, 50_000.0],
                "overdue_amount": [50_000.0, 1_000.0],
                "max_overdue_days": [105, 10],
                "loan_count": [1, 1],
            }
        )
        result = top_risk_customers(customers, ["住宿餐饮"], top_n=10)
        reason = result.iloc[0]["reason"]
        self.assertIn("M3+", reason)
        self.assertIn("新客首贷", reason)
        self.assertIn("行业风险溢价", reason)


if __name__ == "__main__":
    unittest.main()
