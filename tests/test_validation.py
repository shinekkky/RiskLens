"""证据验证测试：数值、口径、时间、归因恒等式与证据覆盖。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.analysis.validation import validate_analysis
from risklens.semantic.catalog import get_metric
from risklens.tools.schemas import EvidenceStore

DATA_START = "2024-11"
DATA_END = "2026-10"
PLAN = {
    "window": {
        "base_start": "2026-05",
        "base_end": "2026-07",
        "current_start": "2026-08",
        "current_end": "2026-10",
        "trend_start": "2025-11",
    }
}


def _store_with_value(value: float = 0.03) -> EvidenceStore:
    store = EvidenceStore()
    metric = get_metric("overdue_rate")
    store.add(
        task_id="RL-TEST",
        tool_name="query_metric",
        metric_id="overdue_rate",
        data={"value": value},
        values={"value": value},
        definition=metric.to_dict(),
        sql="SELECT SUM(overdue_amount) FROM v_loan_risk",
    )
    return store


def _finding(value: float = 0.03, evidence_id: str | None = "EV-0001") -> dict:
    return {
        "text": "当期逾期率为 3.00%",
        "kind": "verified_fact",
        "evidence_ids": [evidence_id] if evidence_id else [],
        "claims": [
            {
                "label": "逾期率",
                "value": value,
                "evidence_id": evidence_id,
                "path": "value",
            }
        ]
        if evidence_id
        else [],
    }


class TestValidation(unittest.TestCase):
    def test_valid_evidence_passes(self) -> None:
        result = validate_analysis([_finding()], _store_with_value(), PLAN, DATA_START, DATA_END)
        self.assertEqual(result.status, "verified")
        self.assertEqual(result.unsupported_claims, 0)
        self.assertTrue(all(check.passed for check in result.checks))

    def test_numeric_mismatch_fails(self) -> None:
        result = validate_analysis([_finding(0.04)], _store_with_value(0.03), PLAN, DATA_START, DATA_END)
        self.assertEqual(result.status, "failed")
        self.assertIn("numeric_consistency", result.failed_checks())
        self.assertEqual(result.unsupported_claims, 1)

    def test_missing_evidence_reduces_coverage(self) -> None:
        result = validate_analysis([_finding(evidence_id=None)], _store_with_value(), PLAN, DATA_START, DATA_END)
        self.assertEqual(result.evidence_coverage, 0.0)
        self.assertIn(result.status, ("partial", "failed"))

    def test_attribution_identity_fails(self) -> None:
        store = _store_with_value()
        metric = get_metric("overdue_rate")
        store.add(
            task_id="RL-TEST",
            tool_name="attribute_risk_change",
            metric_id="overdue_rate",
            data={
                "dimensions": {
                    "industry": {
                        "records": [
                            {
                                "risk_effect": 0.10,
                                "mix_effect": 0.02,
                                "interaction": 0.0,
                                "contribution_share": 1.0,
                            }
                        ],
                        "total_delta": 0.10,
                    }
                }
            },
            values={},
            definition=metric.to_dict(),
            sql="SELECT SUM(overdue_amount) FROM v_loan_risk",
        )
        result = validate_analysis([], store, PLAN, DATA_START, DATA_END)
        self.assertEqual(result.status, "failed")
        self.assertIn("attribution_identity", result.failed_checks())

    def test_overlapping_windows_fail(self) -> None:
        plan = {
            "window": {
                "base_start": "2026-07",
                "base_end": "2026-08",
                "current_start": "2026-08",
                "current_end": "2026-10",
            }
        }
        result = validate_analysis([_finding()], _store_with_value(), plan, DATA_START, DATA_END)
        self.assertIn("time_window", result.failed_checks())

    def test_out_of_range_window_fails(self) -> None:
        plan = {
            "window": {
                "base_start": "2023-01",
                "base_end": "2023-03",
                "current_start": "2026-08",
                "current_end": "2026-10",
            }
        }
        result = validate_analysis([_finding()], _store_with_value(), plan, DATA_START, DATA_END)
        self.assertIn("time_window", result.failed_checks())

    def test_metric_definition_snapshot_mismatch_fails(self) -> None:
        store = EvidenceStore()
        store.add(
            task_id="RL-TEST",
            tool_name="query_metric",
            metric_id="overdue_rate",
            values={"value": 0.03},
            data={"value": 0.03},
            definition={"metric_id": "overdue_rate", "formula": "错误公式"},
            sql="SELECT SUM(overdue_amount) FROM v_loan_risk",
        )
        result = validate_analysis([], store, PLAN, DATA_START, DATA_END)
        self.assertIn("metric_definition", result.failed_checks())


if __name__ == "__main__":
    unittest.main()
