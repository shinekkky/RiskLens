"""错误恢复与重试策略测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.agent.recovery import (
    ACTION_REPLAN,
    ACTION_RETRY,
    ACTION_STOP,
    RecoveryManager,
)
from risklens.agent.retry_policy import RetryPolicy


class TestRecoveryDecisions(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = RecoveryManager()
        self.arguments = {"metric_id": "overdue_rate", "start": "2026-08", "end": "2026-10"}

    def decide(self, error_type: str, attempt: int = 1):
        return self.manager.decide(
            error_type=error_type,
            tool_name="query_metric",
            attempt=attempt,
            arguments=self.arguments,
        )

    def test_permission_denied_never_retries(self) -> None:
        decision = self.decide("permission_denied")
        self.assertEqual(decision.action, ACTION_STOP)
        self.assertIn("禁止重试", decision.reason)

    def test_empty_data_stops_attribution(self) -> None:
        decision = self.decide("empty_data")
        self.assertEqual(decision.action, ACTION_STOP)
        self.assertIn("证据不足", decision.reason)

    def test_metric_not_found_replans(self) -> None:
        self.assertEqual(self.decide("metric_not_found").action, ACTION_REPLAN)

    def test_schema_mismatch_replans(self) -> None:
        self.assertEqual(self.decide("schema_mismatch").action, ACTION_REPLAN)

    def test_timeout_retries_and_shrinks_window(self) -> None:
        decision = self.decide("timeout", attempt=1)
        self.assertEqual(decision.action, ACTION_RETRY)
        self.assertGreater(decision.modified_arguments["start"], self.arguments["start"])

    def test_timeout_stops_after_max_retries(self) -> None:
        decision = self.decide("timeout", attempt=3)
        self.assertEqual(decision.action, ACTION_STOP)

    def test_tool_failure_retries_once(self) -> None:
        self.assertEqual(self.decide("tool_failure", attempt=1).action, ACTION_RETRY)
        self.assertEqual(self.decide("tool_failure", attempt=3).action, ACTION_STOP)

    def test_validation_failure_stops(self) -> None:
        self.assertEqual(self.decide("validation_failed").action, ACTION_STOP)


class TestRetryPolicy(unittest.TestCase):
    def test_retry_limit(self) -> None:
        policy = RetryPolicy()
        self.assertTrue(policy.can_retry(1))
        self.assertTrue(policy.can_retry(2))
        self.assertFalse(policy.can_retry(3))

    def test_budget(self) -> None:
        policy = RetryPolicy()
        ok, _ = policy.budget_ok(0, 0.0)
        self.assertTrue(ok)
        ok, reason = policy.budget_ok(999, 0.0)
        self.assertFalse(ok)
        self.assertIn("步数", reason)

    def test_error_classification(self) -> None:
        policy = RetryPolicy()
        self.assertTrue(policy.is_retryable("timeout"))
        self.assertTrue(policy.is_replannable("metric_not_found"))
        self.assertTrue(policy.is_non_retryable("permission_denied"))


if __name__ == "__main__":
    unittest.main()
