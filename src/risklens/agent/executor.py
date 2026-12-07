"""Agent Executor：按计划选择工具、执行、恢复、验证并生成报告。

执行链路：
    Planning -> Tool(s) -> Recovery(可选) -> Findings -> Verify Evidence -> Report
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..config import DB_PATH, REPORTS_DIR
from ..db import query_df
from ..report.charts import (
    plot_contribution,
    plot_segment_comparison,
    plot_shares,
    plot_top_customers,
    plot_trend,
)
from ..report.markdown import render_risk_report
from ..semantic.catalog import METRICS, find_metric
from ..tools import (
    ToolContext,
    ToolResult,
    default_registry,
)
from ..tracing import TraceRecorder
from .narrative import build_findings
from .planner import Planner, PlannerUnavailable, RuleBasedPlanner
from .prompts import TASK_LABELS, TASK_METRIC_QUERY, TASK_TREND
from .recovery import ACTION_REPLAN, ACTION_RETRY, RecoveryManager
from .retry_policy import RetryPolicy
from .state import (
    FINDING_HYPOTHESIS,
    AgentResult,
    AgentState,
    Finding,
    findings_to_dicts,
)

# 工具的标准执行顺序（由数据依赖决定，而不是让 LLM 随意排序）
TOOL_ORDER = (
    "get_metric",
    "query_metric",
    "analyze_trend",
    "detect_anomaly",
    "attribute_risk_change",
    "rank_risky_customers",
    "get_concentration",
    "get_schema",
    "execute_sql",
)


class AgentExecutor:
    def __init__(
        self,
        db_path: Path | str = DB_PATH,
        reports_dir: Path | str = REPORTS_DIR,
        registry=None,
        planner: Planner | None = None,
        recorder: TraceRecorder | None = None,
        risk_gate=None,
        validator=None,
    ):
        self.db_path = Path(db_path)
        self.reports_dir = Path(reports_dir)
        self.charts_dir = self.reports_dir / "charts"
        self.registry = registry or default_registry()
        self.planner = planner or Planner()
        self.recorder = recorder or TraceRecorder()
        self.policy = RetryPolicy()
        self.recovery = RecoveryManager(self.policy)
        # 4.5 风险感知执行：门控为 None 时行为与原实现完全一致
        self.risk_gate = risk_gate
        self.validator = validator
        self._data_start = ""
        self._data_end = ""

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def run(
        self,
        question: str,
        *,
        write_report: bool = True,
        planner_mode: str | None = None,
    ) -> AgentResult:
        planner = Planner(mode=planner_mode) if planner_mode else self.planner
        task_id = self.recorder.start_task(question, planner="auto")
        data_start, data_end = self._data_range()
        self._data_start, self._data_end = data_start, data_end

        planning_started = time.perf_counter()
        try:
            plan = planner.plan(question, data_start, data_end)
        except (PlannerUnavailable, ValueError) as exc:
            elapsed = (time.perf_counter() - planning_started) * 1000
            self.recorder.step(
                task_id,
                "planning",
                output_summary="规划失败",
                status="failed",
                latency_ms=elapsed,
                error=str(exc),
            )
            self.recorder.finish_task(task_id, "failed", error=str(exc))
            return self._failure_result(task_id, question, str(exc), "failed")

        planner_used = plan.planner
        windows = plan.windows(data_start, data_end)
        self.recorder.update_plan(task_id, plan.to_dict(), planner_used, plan.task_type)
        self.recorder.step(
            task_id,
            "planning",
            output_summary=(
                f"任务类型={TASK_LABELS.get(plan.task_type, plan.task_type)}；"
                f"指标={plan.metric_id}；维度={plan.dimensions or ['时间']}；"
                f"工具={plan.required_tools}"
            ),
            latency_ms=(time.perf_counter() - planning_started) * 1000,
            input={"question": question, "data_range": [data_start, data_end]},
        )

        state = AgentState(
            task_id=task_id,
            question=question,
            plan=plan,
            data_start=data_start,
            data_end=data_end,
            planner=planner_used,
            windows=windows,
        )
        context = ToolContext(
            db_path=self.db_path,
            data_start=data_start,
            data_end=data_end,
            evidence=state.evidence,
            task_id=task_id,
        )

        selected = [name for name in TOOL_ORDER if name in plan.required_tools]
        aborted = False
        for name in selected:
            ok, reason = self.policy.budget_ok(state.step_count, state.elapsed_seconds())
            if not ok:
                self.recorder.step(
                    task_id, "recovery", output_summary=reason, status="failed"
                )
                state.add_error(tool=name, error_type="budget_exceeded", message=reason, action="stop")
                state.status = "partial"
                break

            arguments = self._arguments_for(name, state)
            result = self._run_tool(name, arguments, state, context)
            if result is None:
                state.status = "partial"
                break
            if result.success:
                state.results[name] = result
                continue

            state.add_error(
                tool=name,
                error_type=result.error_type or "tool_failure",
                message=result.error or "",
                action="stop",
            )
            if result.error_type == "permission_denied":
                state.add_finding(
                    Finding(
                        text=(
                            "执行被安全边界中止：SQL 未通过只读 / 白名单 / 单语句校验，"
                            "系统拒绝执行且不会尝试绕过。"
                        ),
                        kind=FINDING_HYPOTHESIS,
                    )
                )
                state.status = "failed"
                aborted = True
                break
            if name in ("get_metric", "query_metric"):
                state.status = "failed"
                aborted = True
                break
            state.status = "partial"

        # ---------------- 结论生成 ----------------
        build_findings(state)

        # ---------------- 证据验证 ----------------
        if not aborted:
            self._verify(state, context)

        # ---------------- 报告 ----------------
        if state.status == "running":
            state.status = "completed"
        if state.validation:
            if state.validation.get("status") == "failed":
                state.status = "failed"
            elif state.validation.get("status") == "partial" and state.status == "completed":
                state.status = "partial"

        try:
            state.charts = self._render_charts(state)
        except Exception as exc:  # noqa: BLE001 - 图表失败不影响报告
            state.charts = {"_error": str(exc)}

        if write_report:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            state.report_path = self.reports_dir / f"analysis_{stamp}_{plan.task_type}.md"

        bundle = self._bundle(state)
        try:
            state.report_md = render_risk_report(bundle)
        except Exception as exc:  # noqa: BLE001
            state.report_md = f"# 风险分析报告：{question}\n\n报告渲染失败：{exc}"
            state.add_error(tool="report", error_type="report_failed", message=str(exc), action="stop")
            state.status = "partial"

        if write_report and state.report_path:
            state.report_path.write_text(state.report_md, encoding="utf-8")
            (self.reports_dir / "latest_analysis.md").write_text(
                state.report_md, encoding="utf-8"
            )

        task = self.recorder.get_task(task_id) or {}
        trace = task.get("steps", [])
        self.recorder.step(
            task_id,
            "report",
            output_summary=f"报告 {len(state.report_md)} 字符；证据 {len(state.evidence.all())} 条",
            latency_ms=0.0,
        )
        self.recorder.finish_task(
            task_id,
            state.status,
            summary=state.report_md.splitlines()[0] if state.report_md else "",
        )
        task = self.recorder.get_task(task_id) or {}
        trace = task.get("steps", trace)

        return AgentResult(
            task_id=task_id,
            question=question,
            status=state.status,
            planner=state.planner,
            plan=state.plan.to_dict(),
            metric=state.metric.to_dict(),
            window=state.windows,
            findings=findings_to_dicts(state.findings),
            recommendations=state.recommendations,
            validation=state.validation,
            report_md=state.report_md,
            report_path=state.report_path,
            trace=trace,
            evidence=[item.to_dict() for item in state.evidence.all()],
            tool_results={name: result.to_dict() for name, result in state.results.items()},
            charts=state.charts,
            data_start=data_start,
            data_end=data_end,
            risk_decisions=list(state.risk_decisions),
        )

    # ------------------------------------------------------------------
    # 计划 -> 工具参数
    # ------------------------------------------------------------------
    def _arguments_for(self, tool_name: str, state: AgentState) -> dict:
        plan = state.plan
        window = state.windows
        dimensions = [dim for dim in plan.dimensions if dim != "customer_cohort"]

        if tool_name == "get_metric":
            return {"metric_id": plan.metric_id}
        if tool_name == "query_metric":
            mode = "group" if plan.task_type == TASK_METRIC_QUERY and dimensions else "scalar"
            return {
                "metric_id": plan.metric_id,
                "filters": plan.filters,
                "start": window["current_start"],
                "end": window["current_end"],
                "dimensions": dimensions,
                "mode": mode,
            }
        if tool_name == "analyze_trend":
            return {
                "metric_id": plan.metric_id,
                "filters": plan.filters,
                "start": window["trend_start"],
                "end": window["trend_end"],
            }
        if tool_name == "detect_anomaly":
            return {
                "metric_id": plan.metric_id,
                "filters": plan.filters,
                "start": window["trend_start"],
                "end": window["trend_end"],
                "threshold": 2.2,
            }
        if tool_name == "attribute_risk_change":
            return {
                "metric_id": plan.metric_id,
                "filters": plan.filters,
                "base_start": window["base_start"],
                "base_end": window["base_end"],
                "current_start": window["current_start"],
                "current_end": window["current_end"],
                "dimensions": plan.dimensions
                or ["industry", "customer_type", "customer_cohort"],
            }
        if tool_name == "rank_risky_customers":
            return {
                "filters": plan.filters,
                "start": window["current_start"],
                "end": window["current_end"],
                "top_n": 20,
                "high_risk_industries": self._high_risk_industries(state),
            }
        if tool_name == "get_concentration":
            return {
                "filters": plan.filters,
                "start": window["current_start"],
                "end": window["current_end"],
                "base_start": window["base_start"],
                "base_end": window["base_end"],
                "dim": "industry",
            }
        if tool_name == "get_schema":
            return {"keyword": plan.metric_id}
        if tool_name == "execute_sql":
            return {"sql": "", "params": []}
        return {}

    @staticmethod
    def _high_risk_industries(state: AgentState) -> list[str]:
        result = state.result("attribute_risk_change")
        if not result or not result.success:
            return []
        records = (result.data.get("dimensions") or {}).get("industry", {}).get("records", [])
        return [
            str(row["industry"])
            for row in records
            if float(row.get("risk_effect", 0.0)) > 0.01 and float(row.get("contribution", 0.0)) > 0
        ]

    # ------------------------------------------------------------------
    # 工具执行与恢复
    # ------------------------------------------------------------------
    def _run_tool(
        self,
        tool_name: str,
        arguments: dict,
        state: AgentState,
        context: ToolContext,
    ) -> ToolResult | None:
        attempt = 1
        current_arguments = dict(arguments)
        while True:
            ok, reason = self.policy.budget_ok(state.step_count, state.elapsed_seconds())
            if not ok:
                state.add_error(
                    tool=tool_name,
                    error_type="budget_exceeded",
                    message=reason,
                    action="stop",
                )
                return None

            # 4.5 决策点：故障注入 -> 风险门控 -> 低风险走常规路径，
            # 高风险走强化校验。
            # 注入必须在门控**之前**：注入模拟的是"这个任务本身有缺陷"，
            # 执行前校验正是为了发现这类缺陷并修复它。若注入发生在校验之后，
            # 校验看到的永远是干净参数，干预必然零收益。
            if context.fault_hook is not None:
                context.fault_hook(tool_name, current_arguments)

            current_arguments, decision_seq = self._apply_risk_control(
                tool_name, current_arguments, state, context
            )

            tool = self.registry.get(tool_name)
            started = time.perf_counter()
            result = tool.execute(current_arguments, context)
            latency = (time.perf_counter() - started) * 1000
            state.step_count += 1
            step_input = dict(current_arguments)
            step_input["_decision_seq"] = decision_seq
            if result.evidence_ids:
                evidence = context.evidence.get(result.evidence_ids[0])
                if evidence and evidence.sql:
                    step_input["_sql"] = evidence.sql
                    step_input["_sql_params"] = evidence.params
            self.recorder.step(
                state.task_id,
                "tool",
                tool_name=tool_name,
                input=step_input,
                output_summary=self._summarize_result(result),
                status="success" if result.success else "failed",
                latency_ms=latency,
                error=result.error,
                attempt=attempt,
            )
            state.record_step(
                tool_name=tool_name,
                status="success" if result.success else "failed",
                error_type=result.error_type or "",
                latency_ms=latency,
                row_count=self._row_count(result),
                attempt=attempt,
            )
            if result.success:
                return result

            decision = self.recovery.decide(
                error_type=result.error_type or "tool_failure",
                tool_name=tool_name,
                attempt=attempt,
                arguments=current_arguments,
                message=result.error or "",
            )
            self.recorder.step(
                state.task_id,
                "recovery",
                tool_name=tool_name,
                input={
                    "error_type": result.error_type,
                    "attempt": attempt,
                    "action": decision.action,
                },
                output_summary=decision.reason,
                status="retried" if decision.action != "stop" else "failed",
                latency_ms=0.0,
                error=result.error,
                attempt=attempt,
            )
            state.retries.append(
                {
                    "tool": tool_name,
                    "attempt": attempt,
                    "error_type": result.error_type,
                    "action": decision.action,
                    "reason": decision.reason,
                }
            )

            if decision.action == ACTION_RETRY and self.policy.can_retry(attempt):
                current_arguments = decision.modified_arguments or current_arguments
                attempt += 1
                continue

            if decision.action == ACTION_REPLAN and self._replan(
                state, tool_name, result.error_type or "", result.error or ""
            ):
                if tool_name not in state.plan.required_tools:
                    return result
                current_arguments = self._arguments_for(tool_name, state)
                attempt = 1
                continue

            return result

    # ------------------------------------------------------------------
    # 4.5 风险感知执行
    # ------------------------------------------------------------------
    def _apply_risk_control(
        self,
        tool_name: str,
        arguments: dict,
        state: AgentState,
        context: ToolContext,
    ) -> tuple[dict, int]:
        """在执行前做风险判定，并在高风险时执行强化校验。

        没有配置 risk_gate 时直接返回原参数，保证默认行为不变。
        返回 (参数, 决策序号)；决策序号用于把特征与执行结果一一配对。
        """
        if self.risk_gate is None:
            return arguments, -1

        from ..failure.features import RiskContext, build_features

        ctx = RiskContext(
            task_type=state.plan.task_type,
            metric_id=state.plan.metric_id,
            planner=state.planner,
            question=state.question,
            dimensions=list(state.plan.dimensions),
            filters=dict(state.plan.filters),
            window_months=int(state.windows.get("months") or 0),
            required_tools=list(state.plan.required_tools),
            tool_name=tool_name,
            arguments=dict(arguments),
            data_start=self._data_start,
            data_end=self._data_end,
            prior_steps=self._prior_steps(state),
            step_index=len(state.step_log),
            elapsed_ms_before=state.elapsed_seconds() * 1000,
            agent_tool_calls=len(state.step_log),
            agent_recovery_used=bool(state.retries),
        )
        features = build_features(ctx)
        decision = self.risk_gate.decide(features)

        decision_seq = len(state.risk_decisions)
        state.risk_decisions.append(
            {
                "seq": decision_seq,
                "tool_name": tool_name,
                "features": features,
                "decision": decision.to_dict(),
                "arguments": dict(arguments),
            }
        )

        self.recorder.step(
            state.task_id,
            "risk_gate",
            tool_name=tool_name,
            input={
                "seq": decision_seq,
                "action": decision.action,
                "risk_score": round(decision.risk_score, 6),
                "source": decision.source,
                "features": features,
            },
            output_summary=decision.reason,
            status="success",
            latency_ms=0.0,
        )

        if not decision.enhanced or self.validator is None:
            return arguments, decision_seq

        # 高风险：强化校验 / Schema 检查 / 执行前验证
        result = self.validator.inspect(
            tool_name,
            arguments,
            data_start=self._data_start,
            data_end=self._data_end,
            metric_id=state.plan.metric_id,
            intensity=decision.intensity,
        )
        if result.changed:
            self.recorder.step(
                state.task_id,
                "precheck",
                tool_name=tool_name,
                input={
                    "seq": decision_seq,
                    "intensity": result.intensity,
                    "defects": [d.to_dict() for d in result.defects],
                },
                output_summary=(
                    f"执行前发现 {len(result.defects)} 个问题"
                    f"（强度 {result.intensity}），"
                    f"探针 {result.probes_used} 次，参数已修正"
                ),
                status="success",
                latency_ms=0.0,
            )
            return result.fixed_arguments, decision_seq
        return arguments, decision_seq

    @staticmethod
    def _prior_steps(state: AgentState):
        from ..failure.features import PriorStep

        return [
            PriorStep(
                tool_name=item.get("tool_name", ""),
                status=item.get("status", "success"),
                error_type=item.get("error_type", ""),
                latency_ms=float(item.get("latency_ms", 0.0)),
                row_count=int(item.get("row_count", 0)),
                attempt=int(item.get("attempt", 1)),
                recovered=bool(item.get("recovered", False)),
            )
            for item in state.step_log
        ]

    @staticmethod
    def _row_count(result: ToolResult) -> int:
        data = result.data or {}
        if "row_count" in data:
            try:
                return int(data["row_count"])
            except (TypeError, ValueError):
                return 0
        if "records" in data:
            try:
                return len(data["records"])
            except TypeError:
                return 0
        return 0

    def _replan(
        self,
        state: AgentState,
        failed_tool: str,
        error_type: str,
        message: str,
    ) -> bool:
        """有限重规划：只允许一次，且必须保持工具白名单。"""
        if state.replanned:
            return False

        if error_type == "metric_not_found":
            metric = find_metric(state.question) or METRICS["overdue_rate"]
            state.plan.metric_id = metric.metric_id
            state.plan.filters = {
                key: value
                for key, value in state.plan.filters.items()
                if key in metric.dimensions
            }
            state.plan.dimensions = [
                dim
                for dim in state.plan.dimensions
                if dim == "customer_cohort" or dim in metric.dimensions
            ]
            state.replanned = True
            return True

        if error_type == "unsupported_operation":
            state.plan.required_tools = [
                tool for tool in state.plan.required_tools if tool != failed_tool
            ]
            if failed_tool in ("attribute_risk_change", "detect_anomaly"):
                state.plan.task_type = (
                    TASK_TREND if state.metric.computation != "python" else TASK_METRIC_QUERY
                )
            state.replanned = True
            return True

        if error_type in ("schema_mismatch", "sql_syntax", "query_error"):
            try:
                new_plan = RuleBasedPlanner().plan(
                    state.question, state.data_start, state.data_end
                )
            except Exception:  # noqa: BLE001
                return False
            state.plan = new_plan
            state.windows = new_plan.windows(state.data_start, state.data_end)
            state.planner = f"{state.planner}+replan"
            state.replanned = True
            return True

        return False

    @staticmethod
    def _summarize_result(result: ToolResult) -> str:
        if not result.success:
            return f"失败：{result.error or result.error_type}"
        data = result.data
        if "rows" in data:
            return f"返回 {len(data['rows'])} 行"
        if "row_count" in data:
            return f"返回 {data['row_count']} 行"
        if "records" in data:
            return f"返回 {len(data['records'])} 条"
        if "dimensions" in data:
            return f"归因维度：{list(data['dimensions'])}"
        if "tables" in data:
            return f"检索到 {len(data['tables'])} 张表"
        if "status" in data:
            return f"校验状态：{data['status']}"
        if "value" in data:
            return f"结果：{data['value']}"
        return "执行成功"

    # ------------------------------------------------------------------
    # 验证
    # ------------------------------------------------------------------
    def _verify(self, state: AgentState, context: ToolContext) -> None:
        plan_payload = state.plan.to_dict()
        plan_payload["window"] = state.windows
        arguments = {
            "findings": findings_to_dicts(state.findings),
            "plan": plan_payload,
        }
        tool = self.registry.get("verify_evidence")
        started = time.perf_counter()
        result = tool.execute(arguments, context)
        latency = (time.perf_counter() - started) * 1000
        state.step_count += 1
        state.validation = result.data
        self.recorder.step(
            state.task_id,
            "validation",
            tool_name="verify_evidence",
            input={"findings": len(state.findings), "evidence": len(state.evidence.all())},
            output_summary=(
                f"状态={result.data.get('status')}；"
                f"覆盖率={result.data.get('evidence_coverage', 0):.1%}；"
                f"未复算 claim={result.data.get('unsupported_claims')}"
            ),
            status="success" if result.success else "failed",
            latency_ms=latency,
            error=result.error,
        )
        if result.success:
            return
        state.add_error(
            tool="verify_evidence",
            error_type=result.error_type or "validation_failed",
            message=result.error or "",
            action="stop",
        )

    # ------------------------------------------------------------------
    # 图表与报告
    # ------------------------------------------------------------------
    def _render_charts(self, state: AgentState) -> dict:
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        charts: dict[str, str] = {}
        metric = state.metric

        def rel(name: str) -> str:
            return f"charts/{name}"

        trend = state.result("analyze_trend")
        if trend and trend.success:
            df = pd.DataFrame(trend.data["records"])
            anomalies = [
                item["period"]
                for item in (state.result("detect_anomaly").data.get("anomalies", [])
                             if state.result("detect_anomaly") else [])
            ]
            plot_trend(
                df,
                self.charts_dir / f"{stamp}_trend.png",
                title=f"{metric.metric_name}趋势",
                subtitle=f"{df['period'].iloc[0]} ~ {df['period'].iloc[-1]}",
                anomalies=anomalies,
                unit=metric.unit,
            )
            charts["trend"] = rel(f"{stamp}_trend.png")

        attr = state.result("attribute_risk_change")
        if attr and attr.success:
            industry = (attr.data.get("dimensions") or {}).get("industry", {}).get("records")
            if industry:
                plot_contribution(
                    pd.DataFrame(industry),
                    self.charts_dir / f"{stamp}_industry.png",
                    title=f"{metric.metric_name}变化：行业贡献",
                    subtitle="正贡献为风险上升来源；负贡献为风险缓释",
                    group_col="industry",
                )
                charts["industry"] = rel(f"{stamp}_industry.png")
            customer = (attr.data.get("dimensions") or {}).get("customer_type", {}).get("records")
            if customer:
                frame = pd.DataFrame(customer)
                base = frame[["customer_type", "num_base", "den_base"]].rename(
                    columns={"num_base": "num", "den_base": "den"}
                )
                current = frame[["customer_type", "num_cur", "den_cur"]].rename(
                    columns={"num_cur": "num", "den_cur": "den"}
                )
                plot_segment_comparison(
                    base,
                    current,
                    self.charts_dir / f"{stamp}_customer.png",
                    title="客户类型：基期 vs 当期",
                    subtitle="按变化幅度排序",
                )
                charts["customer"] = rel(f"{stamp}_customer.png")

        customers = state.result("rank_risky_customers")
        if customers and customers.success and customers.data.get("records"):
            plot_top_customers(
                pd.DataFrame(customers.data["records"]),
                self.charts_dir / f"{stamp}_customers.png",
                title="高风险客户 TOP12：逾期金额",
                subtitle="风险分 = 逾期金额 + 0.15 × 在贷余额",
            )
            charts["customers"] = rel(f"{stamp}_customers.png")

        concentration = state.result("get_concentration")
        if concentration and concentration.success and concentration.data.get("shares"):
            plot_shares(
                concentration.data["shares"],
                self.charts_dir / f"{stamp}_concentration.png",
                title="行业放款份额",
                subtitle=f"HHI={concentration.data['hhi']:.0f}（{concentration.data['level']}）",
            )
            charts["concentration"] = rel(f"{stamp}_concentration.png")

        return charts

    def _bundle(self, state: AgentState) -> dict:
        return {
            "task_id": state.task_id,
            "question": state.question,
            "status": state.status,
            "planner": state.planner,
            "plan": state.plan.to_dict(),
            "metric": state.metric.to_dict(),
            "window": state.windows,
            "findings": findings_to_dicts(state.findings),
            "recommendations": state.recommendations,
            "validation": state.validation,
            "results": {name: result.data for name, result in state.results.items()},
            "evidence": [item.to_dict() for item in state.evidence.all()],
            "trace": self.recorder.get_task(state.task_id).get("steps", [])
            if self.recorder.get_task(state.task_id)
            else [],
            "charts": state.charts,
            "errors": state.errors,
            "retries": state.retries,
            "report_path": str(state.report_path) if state.report_path else None,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------
    def _data_range(self) -> tuple[str, str]:
        df = query_df(
            self.db_path,
            "SELECT MIN(snapshot_month) AS min_month, MAX(snapshot_month) AS max_month FROM v_loan_risk",
        )
        if df.empty or pd.isna(df.iloc[0]["min_month"]):
            raise RuntimeError(
                "风险快照为空，请先执行 `python -m risklens build-data` 生成演示数据"
            )
        return str(df.iloc[0]["min_month"]), str(df.iloc[0]["max_month"])

    def _failure_result(self, task_id: str, question: str, error: str, status: str) -> AgentResult:
        return AgentResult(
            task_id=task_id,
            question=question,
            status=status,
            planner="none",
            plan={},
            metric={},
            window={},
            findings=[],
            recommendations=[],
            validation=None,
            report_md="",
            report_path=None,
            trace=(self.recorder.get_task(task_id) or {}).get("steps", []),
            evidence=[],
            tool_results={},
            error=error,
        )
