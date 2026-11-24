"""Trace 持久化测试。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.tracing import TraceRecorder


class TestTraceStorage(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "trace.db"
        self.recorder = TraceRecorder(self.db_path)

    def tearDown(self) -> None:
        self.recorder.close()
        self.tempdir.cleanup()

    def test_task_and_step_lifecycle(self) -> None:
        task_id = self.recorder.start_task("测试问题", planner="rules")
        self.assertEqual(task_id, "RL-0001")
        self.recorder.update_plan(
            task_id,
            {"task_type": "metric_query"},
            planner="rules",
            task_type="metric_query",
        )
        self.recorder.step(task_id, "planning", output_summary="规划完成", latency_ms=2.0)
        self.recorder.step(
            task_id,
            "tool",
            tool_name="query_metric",
            input={"metric_id": "overdue_rate"},
            output_summary="返回 1 行",
            latency_ms=10.0,
        )
        self.recorder.finish_task(task_id, "completed", summary="完成")

        task = self.recorder.get_task(task_id)
        self.assertIsNotNone(task)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["step_count"], 2)
        self.assertEqual(len(task["steps"]), 2)
        self.assertEqual(task["steps"][1]["tool_name"], "query_metric")
        self.assertEqual(task["plan"]["task_type"], "metric_query")

    def test_task_id_increments(self) -> None:
        first = self.recorder.start_task("问题 1")
        self.recorder.finish_task(first, "completed")
        second = self.recorder.start_task("问题 2")
        self.assertEqual(second, "RL-0002")

    def test_stats(self) -> None:
        task_id = self.recorder.start_task("问题")
        self.recorder.step(task_id, "tool", tool_name="get_metric", status="success")
        self.recorder.finish_task(task_id, "completed")
        stats = self.recorder.stats()
        self.assertEqual(stats["tasks"], 1)
        self.assertEqual(stats["completed"], 1)

    def test_failed_step_recorded(self) -> None:
        task_id = self.recorder.start_task("问题")
        self.recorder.step(
            task_id,
            "tool",
            tool_name="execute_sql",
            status="failed",
            error="permission denied",
        )
        task = self.recorder.get_task(task_id)
        self.assertEqual(task["steps"][0]["status"], "failed")
        self.assertIn("permission", task["steps"][0]["error"])


if __name__ == "__main__":
    unittest.main()
