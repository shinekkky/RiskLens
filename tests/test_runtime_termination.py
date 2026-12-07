"""Batch 1：运行时安全与终态可靠性测试。

覆盖：
- 共享 Deadline：剩余时间、子预算、到期判定（注入假时钟，不真实等待）；
- 执行链路：规划预算、工具预算、retry / replan 不重置总预算；
- 真正取消：SQL 执行过程中被 progress handler 中断；
- 任务终态：单次写入、不可逆、异常路径收敛；
- 语义保持：缩窗口重试、换指标重规划被拒绝；
- 证据校验异常不得产出已验证结论；
- Trace 故障不影响业务结果。
"""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risklens.agent.contract import TaskContract
from risklens.agent.deadline import Deadline, DeadlineExpired
from risklens.agent.executor import AgentExecutor
from risklens.agent.planner import RuleBasedPlanner
from risklens.agent.recovery import RecoveryManager
from risklens.agent.state import (
    REPORT_SKIPPED,
    VALIDATION_ERROR,
    VALIDATION_REJECTED,
    AgentState,
    AnalysisPlan,
    TaskStatus,
)
from risklens.config import DB_PATH
from risklens.db import QueryTimeout, deadline_scope, query_df
from risklens.tools.base import BaseTool
from risklens.tools.registry import ToolRegistry
from risklens.tools.schemas import ToolContext, ToolResult
from risklens.tracing import TraceRecorder

HAVE_DB = DB_PATH.exists()
DB_SKIP = "演示数据库不存在，先运行 python -m risklens build-data"


class FakeClock:
    """可推进的单调时钟。"""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestDeadline(unittest.TestCase):
    def test_remaining_and_child_timeout(self) -> None:
        clock = FakeClock()
        deadline = Deadline(10.0, clock=clock)
        self.assertFalse(deadline.is_expired())
        self.assertAlmostEqual(deadline.remaining(), 10.0)
        clock.advance(4.0)
        self.assertAlmostEqual(deadline.remaining(), 6.0)
        # 单步预算取配置与剩余时间的较小值
        self.assertAlmostEqual(deadline.child_timeout(30.0), 6.0)
        self.assertAlmostEqual(deadline.child_timeout(2.0), 2.0)

    def test_expiry_raises(self) -> None:
        clock = FakeClock()
        deadline = Deadline(5.0, clock=clock)
        clock.advance(5.0)
        self.assertTrue(deadline.is_expired())
        self.assertEqual(deadline.remaining(), 0.0)
        with self.assertRaises(DeadlineExpired):
            deadline.check("tool")

    def test_invalid_budget(self) -> None:
        with self.assertRaises(ValueError):
            Deadline(0)


class TestTaskStatus(unittest.TestCase):
    def _state(self) -> AgentState:
        plan = AnalysisPlan(task_type="metric_query", metric_id="overdue_rate")
        return AgentState(
            task_id="RL-TEST",
            question="q",
            plan=plan,
            data_start="2024-11",
            data_end="2026-10",
        )

    def test_terminal_is_single_write_and_irreversible(self) -> None:
        state = self._state()
        self.assertTrue(state.finish(TaskStatus.FAILED, reason="boom"))
        self.assertFalse(state.finish(TaskStatus.COMPLETED, reason="late"))
        self.assertFalse(state.finish(TaskStatus.PARTIAL))
        self.assertEqual(state.status, TaskStatus.FAILED)
        self.assertEqual(state.finish_reason, "boom")

    def test_cannot_finish_to_running(self) -> None:
        with self.assertRaises(ValueError):
            self._state().finish(TaskStatus.RUNNING)


class TestSemanticContract(unittest.TestCase):
    def _contract(self) -> TaskContract:
        plan = RuleBasedPlanner().plan(
            "华东地区最近三个月逾期率是多少？", "2024-11", "2026-10"
        )
        windows = plan.windows("2024-11", "2026-10")
        return TaskContract.from_plan(plan, windows)

    def test_equivalent_arguments_pass(self) -> None:
        contract = self._contract()
        windows = contract.to_dict()["windows"]
        args = {
            "metric_id": "overdue_rate",
            "filters": {"region": "华东"},
            "start": windows["current_start"],
            "end": windows["current_end"],
            "dimensions": ["industry"],
            "mode": "group",
        }
        self.assertEqual(contract.violations("query_metric", args), [])

    def test_filter_removal_detected(self) -> None:
        contract = self._contract()
        windows = contract.to_dict()["windows"]
        args = {
            "metric_id": "overdue_rate",
            "filters": {},
            "start": windows["current_start"],
            "end": windows["current_end"],
        }
        self.assertIn("filter_removed:region", contract.violations("query_metric", args))

    def test_window_change_detected(self) -> None:
        contract = self._contract()
        windows = contract.to_dict()["windows"]
        args = {
            "metric_id": "overdue_rate",
            "filters": {"region": "华东"},
            "start": windows["current_start"],
            "end": windows["current_start"],
        }
        self.assertTrue(
            any(v.startswith("window_changed:") for v in contract.violations("query_metric", args))
        )

    def test_metric_swap_detected(self) -> None:
        contract = self._contract()
        self.assertIn(
            "metric_changed:overdue_rate->npl_rate",
            contract.violations("get_metric", {"metric_id": "npl_rate"}),
        )

    def test_recovery_marks_window_shrink_non_equivalent(self) -> None:
        decision = RecoveryManager().decide(
            error_type="timeout",
            tool_name="query_metric",
            attempt=1,
            arguments={"start": "2026-08", "end": "2026-10"},
        )
        self.assertEqual(decision.action, "retry")
        self.assertFalse(decision.equivalent)
        self.assertTrue(decision.semantic_changes)


@unittest.skipUnless(HAVE_DB, DB_SKIP)
class TestSqlCancellation(unittest.TestCase):
    def test_sql_execution_is_interrupted_mid_query(self) -> None:
        deadline = Deadline(0.25)
        heavy = (
            "WITH RECURSIVE c(x) AS ("
            "SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 500000000"
            ") SELECT COUNT(*) AS n FROM c"
        )
        started = time.perf_counter()
        with deadline_scope(deadline), self.assertRaises(QueryTimeout):
            query_df(DB_PATH, heavy)
        elapsed = time.perf_counter() - started
        # 真正在执行过程中中断，而不是等结果全部读完
        self.assertLess(elapsed, 5.0, f"查询未被及时中断：{elapsed:.2f}s")
        self.assertTrue(deadline.is_expired())


class _ScriptedTool(BaseTool):
    """按脚本返回结果的假工具；可记录调用次数并推进假时钟。"""

    def __init__(self, name: str, script, clock: FakeClock | None = None, advance: float = 0.0):
        self.name = name
        self.description = name
        self.input_schema = {"type": "object", "properties": {}}
        self.script = script
        self.clock = clock
        self.advance = advance
        self.calls: list[dict] = []

    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        self.calls.append(dict(arguments))
        if self.clock and self.advance:
            self.clock.advance(self.advance)
        return self.script(arguments, context)


def _registry(*tools: BaseTool) -> ToolRegistry:
    """默认工具集，按名称替换为测试替身。"""
    from risklens.tools import default_registry

    by_name = {tool.name: tool for tool in default_registry().tools()}
    for tool in tools:
        by_name[tool.name] = tool
    registry = ToolRegistry()
    for tool in by_name.values():
        registry.register(tool)
    return registry


def _ok_metric_tool() -> _ScriptedTool:
    return _ScriptedTool(
        "query_metric",
        lambda args, ctx: ToolResult(tool_name="query_metric", success=True, data={"value": 0.01}),
    )


def _verify_tool(result: ToolResult | None = None, raises: bool = False) -> _ScriptedTool:
    def script(args, ctx):
        if raises:
            raise RuntimeError("verifier exploded")
        return result or ToolResult(
            tool_name="verify_evidence",
            success=True,
            data={
                "status": "verified",
                "evidence_coverage": 1.0,
                "unsupported_claims": 0,
                "total_claims": 1,
                "checks": [],
                "issues": [],
            },
        )

    return _ScriptedTool("verify_evidence", script)


def _executor(registry, clock=None, reports_dir=None, planner=None) -> AgentExecutor:
    return AgentExecutor(
        db_path=DB_PATH,
        reports_dir=reports_dir or Path(tempfile.mkdtemp(prefix="risklens-b1-")),
        registry=registry,
        planner=planner,
        recorder=TraceRecorder(enabled=False),
        clock=clock or time.monotonic,
    )


@unittest.skipUnless(HAVE_DB, DB_SKIP)
class TestExecutorBudget(unittest.TestCase):
    def test_planner_consuming_budget_prevents_tool_calls(self) -> None:
        clock = FakeClock()
        metric_tool = _ok_metric_tool()

        class SlowPlanner:
            def plan(self, question, data_start, data_end, *, timeout=None):
                clock.advance(100.0)  # 超过 90s 请求预算
                return RuleBasedPlanner().plan(question, data_start, data_end)

        executor = _executor(
            _registry(metric_tool, _verify_tool()), clock=clock, planner=SlowPlanner()
        )
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.status, TaskStatus.TIMED_OUT)
        self.assertEqual(metric_tool.calls, [])

    def test_retry_does_not_reset_deadline(self) -> None:
        clock = FakeClock()

        def fail_then(_args, _ctx):
            return ToolResult(
                tool_name="query_metric",
                success=False,
                error="临时失败",
                error_type="tool_failure",
            )

        metric_tool = _ScriptedTool("query_metric", fail_then, clock=clock, advance=50.0)
        executor = _executor(_registry(metric_tool, _verify_tool()), clock=clock)
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.status, TaskStatus.TIMED_OUT)
        # 第二次尝试耗尽预算后不得再获得新的三轮额度
        self.assertEqual(len(metric_tool.calls), 2)

    def test_replan_does_not_reset_deadline(self) -> None:
        clock = FakeClock()

        def schema_fail(_args, _ctx):
            return ToolResult(
                tool_name="query_metric",
                success=False,
                error="no such column",
                error_type="schema_mismatch",
            )

        metric_tool = _ScriptedTool("query_metric", schema_fail, clock=clock, advance=50.0)
        executor = _executor(_registry(metric_tool, _verify_tool()), clock=clock)
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.status, TaskStatus.TIMED_OUT)
        # 重规划把 attempt 复位为 1，但总预算没有重置：第二刀后截止
        self.assertEqual(len(metric_tool.calls), 2)


@unittest.skipUnless(HAVE_DB, DB_SKIP)
class TestExecutorSemantics(unittest.TestCase):
    def test_window_shrinking_retry_is_refused(self) -> None:
        clock = FakeClock()

        def timeout(_args, _ctx):
            return ToolResult(
                tool_name="query_metric",
                success=False,
                error="timeout",
                error_type="timeout",
            )

        metric_tool = _ScriptedTool("query_metric", timeout)
        executor = _executor(_registry(metric_tool, _verify_tool()), clock=clock)
        result = executor.run("华东地区最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(len(metric_tool.calls), 1)
        self.assertNotEqual(result.status, TaskStatus.COMPLETED)
        self.assertTrue(
            any(item.get("error_type") == "semantics_changed" for item in result.errors)
        )

    def test_metric_swap_replan_is_refused(self) -> None:
        def missing_metric(_args, _ctx):
            return ToolResult(
                tool_name="query_metric",
                success=False,
                error="未定义的指标",
                error_type="metric_not_found",
            )

        metric_tool = _ScriptedTool("query_metric", missing_metric)
        executor = _executor(_registry(metric_tool, _verify_tool()))
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.plan["metric_id"], "overdue_rate")
        self.assertNotEqual(result.status, TaskStatus.COMPLETED)
        self.assertTrue(
            any(item.get("error_type") == "semantics_changed" for item in result.errors)
        )


@unittest.skipUnless(HAVE_DB, DB_SKIP)
class TestExecutorTerminalStates(unittest.TestCase):
    def test_core_tool_failure_marks_failed(self) -> None:
        def empty(_args, _ctx):
            return ToolResult(
                tool_name="query_metric",
                success=False,
                error="查询结果为空",
                error_type="empty_data",
            )

        executor = _executor(_registry(_ScriptedTool("query_metric", empty), _verify_tool()))
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.status, TaskStatus.FAILED)

    def test_auxiliary_tool_failure_marks_partial(self) -> None:
        def boom(_args, _ctx):
            return ToolResult(
                tool_name="analyze_trend",
                success=False,
                error="工具异常",
                error_type="empty_data",
            )

        executor = _executor(
            _registry(_ok_metric_tool(), _ScriptedTool("analyze_trend", boom), _verify_tool())
        )
        result = executor.run("最近一年逾期率趋势如何？", write_report=False)
        self.assertEqual(result.status, TaskStatus.PARTIAL)

    def test_verifier_exception_cannot_complete(self) -> None:
        executor = _executor(_registry(_ok_metric_tool(), _verify_tool(raises=True)))
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.validation_status, VALIDATION_ERROR)
        self.assertNotEqual(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertEqual(result.facts(), [])

    def test_verifier_rejection_cannot_complete(self) -> None:
        rejected = ToolResult(
            tool_name="verify_evidence",
            success=False,
            data={
                "status": "failed",
                "evidence_coverage": 0.0,
                "unsupported_claims": 1,
                "total_claims": 1,
                "checks": [],
                "issues": ["数值不一致"],
            },
            error="证据校验未通过",
            error_type="validation_failed",
        )
        executor = _executor(_registry(_ok_metric_tool(), _verify_tool(result=rejected)))
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.validation_status, VALIDATION_REJECTED)
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("未经验证的数据事实", result.report_md)

    def test_invalid_verifier_structure_is_error(self) -> None:
        bad = ToolResult(tool_name="verify_evidence", success=True, data={})
        executor = _executor(_registry(_ok_metric_tool(), _verify_tool(result=bad)))
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.validation_status, VALIDATION_ERROR)
        self.assertNotEqual(result.status, TaskStatus.COMPLETED)

    def test_chart_failure_does_not_override_status(self) -> None:
        executor = _executor(_registry(_ok_metric_tool(), _verify_tool()))

        def explode(_state):
            raise RuntimeError("plot crashed")

        executor._render_charts = explode  # type: ignore[method-assign]
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.status, TaskStatus.COMPLETED)
        self.assertIn("_error", result.charts)

    def test_report_write_failure_is_separate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "reports"
            blocker.write_text("not a directory", encoding="utf-8")
            executor = _executor(
                _registry(_ok_metric_tool(), _verify_tool()), reports_dir=blocker
            )
            result = executor.run("最近三个月逾期率是多少？", write_report=True)
        self.assertEqual(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.report_status, REPORT_SKIPPED)

    def test_trace_failure_does_not_change_outcome(self) -> None:
        recorder = TraceRecorder(enabled=False)

        def raise_step(*_args, **_kwargs):
            raise RuntimeError("trace storage unavailable")

        recorder.storage = type("S", (), {"add_step": staticmethod(raise_step)})()  # type: ignore[assignment]
        executor = AgentExecutor(
            db_path=DB_PATH,
            reports_dir=Path(tempfile.mkdtemp(prefix="risklens-b1-")),
            registry=_registry(_ok_metric_tool(), _verify_tool()),
            recorder=recorder,
        )
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.task_id, "RL-NOTRACE")


class TestExecutorInitFailure(unittest.TestCase):
    def test_missing_database_returns_failed_result(self) -> None:
        executor = AgentExecutor(
            db_path=Path(tempfile.mkdtemp()) / "missing.db",
            reports_dir=Path(tempfile.mkdtemp(prefix="risklens-b1-")),
            registry=_registry(_verify_tool()),
            recorder=TraceRecorder(enabled=False),
        )
        result = executor.run("最近三个月逾期率是多少？", write_report=False)
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("数据库不存在", result.finish_reason or "")


if __name__ == "__main__":
    unittest.main()
