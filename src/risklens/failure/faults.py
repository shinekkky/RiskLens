"""故障注入：为采集端构造可控、且**与任务属性相关**的正样本。

为什么需要
----------
在当前规则 Planner + 固定合成数据上，真实失败几乎不会自然发生：
历史 Trace 中 tool 级失败为 0。要训练"失败预测"模型，必须有**已知标签**
的正样本，否则无从监督。

注入策略（关键）
----------------
故障不是随机撒的，而是由**任务自身的属性**决定，这样注入才对应真实因果：

1. **失败概率随任务复杂度上升** —— 深链路、多维度、长窗口的分析任务失败率更高；
2. **错误类型由指标 / 工具组合决定** —— 指标口径与工具能力不匹配时，
   失败类型就是 unsupported_operation；维度不被指标支持时是 schema_mismatch；
   窗口越界时是 empty_data；超长窗口是 timeout。

这样，模型在决策时点可观测的特征（指标 ID、工具名、维度数、窗口长度、
SQL 结构）**真的能解释**失败概率与失败类型，而不是在记忆工作负载的排列顺序。

设计原则
--------
1. **不伪造标签**：注入的是真实的工具异常（走真实异常分类、真实恢复策略、
   真实 Trace 落库），标签由实际执行结果推导，而不是预先写死。
2. **可控且可复现**：按 (task_id, tool, attempt) 的确定性哈希决定是否注入，
   同一份工作负载重跑得到同样的注入分布。
3. **覆盖真实错误谱**：sql_syntax / schema_mismatch / timeout /
   query_error / empty_data / permission_denied / metric_not_found /
   unsupported_operation —— 全部是恢复策略里已定义的真实错误类型。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ..semantic.catalog import METRICS

#: 故障类别 -> 注入的错误类型（与 classify_exception 的分类对齐）
FAULT_CLASSES: dict[str, str] = {
    "sql_syntax": "sql_syntax",
    "schema_mismatch": "schema_mismatch",
    "timeout": "timeout",
    "query_error": "query_error",
    "empty_data": "empty_data",
    "permission_denied": "permission_denied",
    "metric_not_found": "metric_not_found",
    "unsupported_operation": "unsupported_operation",
}

#: 注入异常到错误类型的映射表
INJECTABLE_ERRORS: tuple[str, ...] = tuple(FAULT_CLASSES.values())

#: 会真正执行 SQL 的工具
SQL_TOOLS: frozenset[str] = frozenset(
    {
        "query_metric",
        "analyze_trend",
        "detect_anomaly",
        "attribute_risk_change",
        "rank_risky_customers",
        "get_concentration",
        "execute_sql",
    }
)

#: 时序类工具（对 Python 计算的指标不可用）
TIME_SERIES_TOOLS: frozenset[str] = frozenset({"analyze_trend", "detect_anomaly"})

#: 可通过**参数层**注入的缺陷：工具会自然报错，且执行前校验能够提前发现并修复。
#: 这类缺陷是动态干预真正能减少的失败。
PARAM_LEVEL_FAULTS: tuple[str, ...] = (
    "window_out_of_range",
    "unknown_filter_dimension",
    "unknown_filter_value",
    "unsupported_dimension",
)

#: 只能在**执行层**注入的缺陷：资源耗尽类故障，执行前校验无法预防，
#: 只能由既有的重试 / 恢复策略处理。这类故障构成干预效果的上界。
EXECUTION_LEVEL_FAULTS: tuple[str, ...] = ("timeout",)

_MESSAGES: dict[str, str] = {
    "sql_syntax": "SQL 语法错误：near \"FROM\": syntax error",
    "schema_mismatch": "no such column: risk_score",
    "timeout": "查询超时：超过 30s 限制",
    "query_error": "SQL 执行失败：database is locked",
    "empty_data": "查询结果为空",
    "permission_denied": "检测到未授权表：fact_secret",
    "metric_not_found": "未定义的指标：risk_index",
    "unsupported_operation": "指标暂不支持该操作",
}


@dataclass
class FaultPlan:
    """一次故障注入计划。"""

    task_id: str
    tool_name: str
    attempt: int
    error_type: str
    fault_class: str
    message: str

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "tool_name": self.tool_name,
            "attempt": self.attempt,
            "error_type": self.error_type,
            "fault_class": self.fault_class,
            "message": self.message,
        }


def _hash_int(*parts: str) -> int:
    raw = "|".join(parts).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:16], 16)


class FaultInjector:
    """确定性故障注入器：失败概率随复杂度上升，错误类型由属性决定。"""

    def __init__(
        self,
        rate: float = 0.25,
        seed: str = "risklens",
        *,
        classes: tuple[str, ...] | None = None,
        complexity_slope: float = 0.55,
    ):
        if not 0.0 <= rate <= 1.0:
            raise ValueError("注入率必须落在 [0, 1]")
        self.rate = rate
        self.seed = seed
        self.classes = tuple(classes) if classes else tuple(FAULT_CLASSES)
        #: 复杂度对失败概率的放大系数
        self.complexity_slope = complexity_slope

    # ------------------------------------------------------------------
    def _hash(self, task_id: str, tool_name: str, attempt: int) -> int:
        return _hash_int(self.seed, task_id, tool_name, str(attempt))

    def complexity(self, arguments: dict) -> float:
        """由工具参数估计任务复杂度（0~1）。

        与 features.py 中的复杂度评分同源：维度、过滤、窗口长度、
        工具链路长度都会放大失败概率。
        """
        dimensions = len(arguments.get("dimensions") or [])
        filters = len(arguments.get("filters") or {})
        months = 0
        start, end = arguments.get("start"), arguments.get("end")
        if isinstance(start, str) and isinstance(end, str):
            try:
                sy, sm = int(start[:4]), int(start[5:7])
                ey, em = int(end[:4]), int(end[5:7])
                months = max(0, (ey * 12 + em) - (sy * 12 + sm) + 1)
            except (ValueError, IndexError):
                months = 0
        score = (
            0.35 * min(dimensions / 3.0, 1.0)
            + 0.25 * min(filters / 3.0, 1.0)
            + 0.40 * min(months / 24.0, 1.0)
        )
        return min(score, 1.0)

    def failure_probability(self, arguments: dict) -> float:
        """失败概率 = 基础概率 + 复杂度放大。"""
        probability = self.rate + self.complexity_slope * self.complexity(arguments)
        return min(probability, 0.95)

    def choose_error_type(self, tool_name: str, arguments: dict) -> str:
        """由指标 / 工具组合决定错误类型。"""
        metric_id = str(arguments.get("metric_id") or "")
        metric = METRICS.get(metric_id)
        dimensions = list(arguments.get("dimensions") or [])
        filters = dict(arguments.get("filters") or {})

        # 1) 时序工具遇到 Python 计算的指标 -> 不支持该操作
        if tool_name in TIME_SERIES_TOOLS and metric is not None:
            if metric.computation == "python":
                return FAULT_CLASSES["unsupported_operation"]

        # 2) 维度不被指标支持 -> Schema 不匹配
        if metric is not None and dimensions:
            for dim in dimensions:
                if dim != "customer_cohort" and dim not in metric.dimensions:
                    return FAULT_CLASSES["schema_mismatch"]

        # 3) 过滤维度不被指标支持 -> Schema 不匹配
        if metric is not None and filters:
            for dim in filters:
                if dim not in metric.dimensions:
                    return FAULT_CLASSES["schema_mismatch"]

        # 4) 长窗口 -> 超时
        if self.complexity(arguments) >= 0.55:
            return FAULT_CLASSES["timeout"]

        # 5) 其余情况在若干错误类型中按哈希确定性选择
        digest = _hash_int(self.seed, tool_name, metric_id, "class")
        pool = (
            "sql_syntax",
            "query_error",
            "empty_data",
            "metric_not_found",
            "unsupported_operation",
        )
        return FAULT_CLASSES[pool[digest % len(pool)]]

    def plan(
        self,
        task_id: str,
        tool_name: str,
        attempt: int = 1,
        arguments: dict | None = None,
    ) -> FaultPlan | None:
        """决定该次工具调用是否注入故障。"""
        if self.rate <= 0 or tool_name not in SQL_TOOLS:
            return None
        arguments = arguments or {}
        probability = self.failure_probability(arguments)
        digest = self._hash(task_id, tool_name, attempt)
        if (digest % 10_000) / 10_000.0 >= probability:
            return None
        error_type = self.choose_error_type(tool_name, arguments)
        return FaultPlan(
            task_id=task_id,
            tool_name=tool_name,
            attempt=attempt,
            error_type=error_type,
            fault_class=error_type,
            message=_MESSAGES.get(error_type, "注入的故障"),
        )

    def to_dict(self) -> dict:
        return {
            "rate": self.rate,
            "seed": self.seed,
            "classes": list(self.classes),
            "complexity_slope": self.complexity_slope,
        }


class ParamLevelInjector:
    """参数层缺陷注入：改坏参数，而不是凭空抛异常。

    与 :class:`FaultInjector` 的区别很关键：

    - 抛异常的注入发生在工具边界，**执行前校验看不到**，因此动态干预
      对这类故障无能为力，实验必然显示"零收益"；
    - 参数层注入让缺陷真实存在于参数里，工具会自然报错，而执行前的
      Schema 检查 / 参数校验 / 探针**能够提前发现并修复**。

    这才是 4.5 想验证的机制：风险预测把资源集中到高风险任务上，
    在执行前把能修的问题修掉，从而真正降低失败率。
    """

    def __init__(
        self,
        rate: float = 0.25,
        seed: str = "risklens",
        *,
        complexity_slope: float = 0.55,
        classes: tuple[str, ...] | None = None,
    ):
        if not 0.0 <= rate <= 1.0:
            raise ValueError("注入率必须落在 [0, 1]")
        self.rate = rate
        self.seed = seed
        self.complexity_slope = complexity_slope
        self.classes = tuple(classes) if classes else PARAM_LEVEL_FAULTS

    def _hash(self, *parts: str) -> int:
        return _hash_int(self.seed, *parts)

    def complexity(self, arguments: dict) -> float:
        """与 FaultInjector 同源的复杂度估计。"""
        dimensions = len(arguments.get("dimensions") or [])
        filters = len(arguments.get("filters") or {})
        months = 0
        start, end = arguments.get("start"), arguments.get("end")
        if isinstance(start, str) and isinstance(end, str):
            try:
                sy, sm = int(start[:4]), int(start[5:7])
                ey, em = int(end[:4]), int(end[5:7])
                months = max(0, (ey * 12 + em) - (sy * 12 + sm) + 1)
            except (ValueError, IndexError):
                months = 0
        score = (
            0.35 * min(dimensions / 3.0, 1.0)
            + 0.25 * min(filters / 3.0, 1.0)
            + 0.40 * min(months / 24.0, 1.0)
        )
        return min(score, 1.0)

    def failure_probability(self, arguments: dict) -> float:
        return min(self.rate + self.complexity_slope * self.complexity(arguments), 0.95)

    def plan(self, task_id: str, tool_name: str, attempt: int = 1, arguments: dict | None = None) -> str | None:
        """决定是否注入参数层缺陷，返回缺陷类别。"""
        if self.rate <= 0 or tool_name not in SQL_TOOLS:
            return None
        arguments = arguments or {}
        probability = self.failure_probability(arguments)
        digest = self._hash(task_id, tool_name, str(attempt))
        if (digest % 10_000) / 10_000.0 >= probability:
            return None
        return self.classes[digest % len(self.classes)]

    def corrupt(
        self,
        fault_class: str,
        tool_name: str,
        arguments: dict,
        *,
        data_start: str = "",
        data_end: str = "",
    ) -> dict:
        """按缺陷类别改坏参数，返回新的参数副本。"""
        args = dict(arguments or {})
        if fault_class == "window_out_of_range":
            # 窗口整体落在数据范围之外 -> clamp_window 会抛 EmptyDataError
            if data_end:
                args["start"] = "1999-01"
                args["end"] = "1999-06"
                args["base_start"] = "1999-01"
                args["base_end"] = "1999-06"
        elif fault_class == "unknown_filter_dimension":
            filters = dict(args.get("filters") or {})
            filters["not_a_dimension"] = "x"
            args["filters"] = filters
        elif fault_class == "unknown_filter_value":
            filters = dict(args.get("filters") or {})
            if filters:
                key = sorted(filters)[0]
                filters[key] = "不存在的取值"
            else:
                filters["region"] = "火星"
            args["filters"] = filters
        elif fault_class == "unsupported_dimension":
            dims = list(args.get("dimensions") or [])
            dims.append("not_a_column")
            args["dimensions"] = dims
        return args

    def to_dict(self) -> dict:
        return {
            "rate": self.rate,
            "seed": self.seed,
            "classes": list(self.classes),
            "complexity_slope": self.complexity_slope,
        }
