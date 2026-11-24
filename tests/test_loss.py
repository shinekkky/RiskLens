"""预期损失 EL = PD × LGD × EAD 测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.analysis.loss import compute_expected_loss
from risklens.config import DB_PATH


@unittest.skipUnless(DB_PATH.exists(), "演示数据库不存在，先运行 python -m risklens build-data")
class TestExpectedLoss(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.overall = compute_expected_loss(DB_PATH, "2026-10")
        cls.east = compute_expected_loss(DB_PATH, "2026-10", {"region": "华东"})

    def test_identity_holds(self) -> None:
        for result in (self.overall, self.east):
            self.assertAlmostEqual(
                result["expected_loss"],
                result["pd"] * result["lgd"] * result["ead"],
                places=6,
            )

    def test_components_are_defined(self) -> None:
        for key in ("pd", "lgd", "ead", "recovery_rate", "expected_loss_rate"):
            self.assertIn(key, self.overall)
        self.assertGreater(self.overall["ead"], 0)
        self.assertGreater(self.overall["pd"], 0)
        self.assertGreater(self.overall["expected_loss_rate"], 0)

    def test_lgd_bounds(self) -> None:
        self.assertGreaterEqual(self.overall["lgd"], 0.20)
        self.assertLessEqual(self.overall["lgd"], 0.95)

    def test_lookback_is_twelve_months(self) -> None:
        self.assertEqual(self.overall["lookback_start"], "2025-11")
        self.assertEqual(self.overall["lookback_end"], "2026-10")

    def test_region_filter_reduces_ead(self) -> None:
        self.assertGreater(self.overall["ead"], self.east["ead"])
        self.assertEqual(len(self.east["rating_detail"]), 4)


if __name__ == "__main__":
    unittest.main()
