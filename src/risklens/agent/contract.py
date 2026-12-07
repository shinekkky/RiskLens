"""原始任务语义契约。

为什么需要
----------
恢复策略（retry / replan / 执行前修复）可以修复参数格式，但**不允许**悄悄改变
用户问题的业务含义：移除过滤条件、扩大或缩小日期窗口、替换指标、改变维度或
粒度、把具体任务换成另一类任务。

本模块把计划阶段的业务约束冻结成 :class:`TaskContract`，任何即将执行的工具
参数都必须通过 :meth:`TaskContract.violations` 校验。不符合契约的参数不会
被执行，也不会被当作原任务成功。

字段依据 RiskLens 现有计划结构（``AnalysisPlan`` 与 ``plan.windows()``），
而不是照抄某个通用模板。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - 仅类型标注
    from .state import AnalysisPlan

#: 每个工具实际使用的窗口参数与计划窗口名的对应关系。
#: 与 ``AgentExecutor._arguments_for`` 保持一致；不一致会导致契约误判，
#: 因此由 :meth:`TaskContract.from_plan` 与执行器共同维护。
TOOL_WINDOW_KEYS: dict[str, dict[str, str]] = {
    "query_metric": {"start": "current_start", "end": "current_end"},
    "analyze_trend": {"start": "trend_start", "end": "trend_end"},
    "detect_anomaly": {"start": "trend_start", "end": "trend_end"},
    "attribute_risk_change": {
        "base_start": "base_start",
        "base_end": "base_end",
        "current_start": "current_start",
        "current_end": "current_end",
    },
    "rank_risky_customers": {"start": "current_start", "end": "current_end"},
    "get_concentration": {"start": "current_start", "end": "current_end"},
}

#: 会接收 ``dimensions`` 参数的工具
DIMENSION_TOOLS = frozenset({"query_metric", "attribute_risk_change"})

#: 会接收 ``filters`` 参数的工具
FILTER_TOOLS = frozenset(
    {
        "query_metric",
        "analyze_trend",
        "detect_anomaly",
        "attribute_risk_change",
        "rank_risky_customers",
        "get_concentration",
    }
)

#: 会接收 ``metric_id`` 参数的工具
METRIC_TOOLS = frozenset(
    {"get_metric", "query_metric", "analyze_trend", "detect_anomaly", "attribute_risk_change"}
)


@dataclass(frozen=True)
class TaskContract:
    """一次任务的不可变业务约束。"""

    task_type: str
    metric_id: str
    filters: tuple[tuple[str, str], ...] = ()
    dimensions: tuple[str, ...] = ()
    windows: tuple[tuple[str, str], ...] = ()
    months: int = 0

    # ------------------------------------------------------------------
    @classmethod
    def from_plan(
        cls,
        plan: AnalysisPlan,
        windows: Mapping[str, Any],
        *,
        months: int | None = None,
    ) -> TaskContract:
        """从计划与计划窗口构造契约。"""
        window_items = tuple(
            (key, str(windows[key]))
            for key in ("base_start", "base_end", "current_start", "current_end", "trend_start", "trend_end")
            if windows.get(key)
        )
        # customer_cohort 是归因工具内部派生的新老客维度，不作为外部 dimensions
        # 参数传递（query_metric 等会过滤掉它），因此不纳入契约检查。
        dimensions = tuple(
            str(dim) for dim in (plan.dimensions or ()) if dim != "customer_cohort"
        )
        return cls(
            task_type=str(plan.task_type),
            metric_id=str(plan.metric_id),
            filters=tuple(sorted((str(k), str(v)) for k, v in (plan.filters or {}).items())),
            dimensions=dimensions,
            windows=window_items,
            months=int(months if months is not None else windows.get("months", 0) or 0),
        )

    # ------------------------------------------------------------------
    def window(self, name: str) -> str:
        return dict(self.windows).get(name, "")

    def to_dict(self) -> dict:
        return {
            "task_type": self.task_type,
            "metric_id": self.metric_id,
            "filters": dict(self.filters),
            "dimensions": list(self.dimensions),
            "windows": dict(self.windows),
            "months": self.months,
        }

    # ------------------------------------------------------------------
    def violations(self, tool_name: str, arguments: Mapping[str, Any]) -> list[str]:
        """返回参数与契约不一致的语义变更列表；空列表表示等价。"""
        arguments = arguments or {}
        problems: list[str] = []

        if tool_name in METRIC_TOOLS:
            metric_id = str(arguments.get("metric_id") or "")
            if metric_id and metric_id != self.metric_id:
                problems.append(f"metric_changed:{self.metric_id}->{metric_id}")

        if tool_name in FILTER_TOOLS:
            supplied = arguments.get("filters") or {}
            if not isinstance(supplied, Mapping):
                problems.append("filters_invalid")
            else:
                for key, value in self.filters:
                    if key not in supplied:
                        problems.append(f"filter_removed:{key}")
                    elif str(supplied[key]) != value:
                        problems.append(f"filter_changed:{key}")

        if tool_name in DIMENSION_TOOLS and self.dimensions:
            supplied_dims = list(arguments.get("dimensions") or [])
            for dim in self.dimensions:
                if dim not in supplied_dims:
                    problems.append(f"dimension_removed:{dim}")

        expected = TOOL_WINDOW_KEYS.get(tool_name)
        if expected:
            for arg_key, window_key in expected.items():
                supplied = arguments.get(arg_key)
                if supplied is None:
                    continue
                want = self.window(window_key)
                if want and str(supplied) != want:
                    problems.append(f"window_changed:{arg_key}")

        return problems

    # ------------------------------------------------------------------
    def compatible_plan(self, plan: AnalysisPlan) -> list[str]:
        """检查（例如重规划后的）计划是否仍满足原始语义。"""
        problems: list[str] = []
        if str(plan.task_type) != self.task_type:
            problems.append(f"task_type_changed:{self.task_type}->{plan.task_type}")
        if str(plan.metric_id) != self.metric_id:
            problems.append(f"metric_changed:{self.metric_id}->{plan.metric_id}")
        plan_filters = {str(k): str(v) for k, v in (plan.filters or {}).items()}
        for key, value in self.filters:
            if plan_filters.get(key) != value:
                problems.append(f"filter_changed:{key}")
        plan_dims = {str(dim) for dim in (plan.dimensions or ())}
        for dim in self.dimensions:
            if dim not in plan_dims:
                problems.append(f"dimension_removed:{dim}")
        return problems
