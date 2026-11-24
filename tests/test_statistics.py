"""通用统计工具测试（A/B 实验统计已迁出）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.analysis.statistics import relative_change, wilson_ci, z_critical


class TestStatistics(unittest.TestCase):
    def test_z_critical(self) -> None:
        self.assertAlmostEqual(z_critical(0.05), 1.959964, places=5)

    def test_wilson_ci_contains_point(self) -> None:
        low, high = wilson_ci(50, 200)
        self.assertLess(low, 0.25)
        self.assertGreater(high, 0.25)

    def test_wilson_ci_empty_sample(self) -> None:
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

    def test_relative_change(self) -> None:
        self.assertAlmostEqual(relative_change(120, 100), 0.2)
        self.assertTrue(relative_change(1, 0) != relative_change(1, 0))  # NaN


if __name__ == "__main__":
    unittest.main()
