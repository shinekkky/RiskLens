"""4.5 动态干预机制：风险感知执行。

执行链路
--------
::

    用户提交 SQL 分析任务
            ↓
    提取任务特征与 Agent 执行状态          ← 只用决策时点可观测的信息
            ↓
    ML 模型预测任务失败概率
            ↓
    ┌───────────────┬──────────────────────────────┐
    │ 低风险        │ 高风险                        │
    │ 常规校验与执行 │ 强化校验 / Schema 检查 /     │
    │               │ 执行前验证（探针 + 参数修复）  │
    └───────────────┴──────────────────────────────┘
            ↓
    记录执行结果，评估干预效果

三种门控策略
------------
:class:`RuleRiskGate`   固定规则（不训练模型，作为 4.5 的对照组）
:class:`ModelRiskGate`  ML 模型输出概率 + 阈值
:class:`AlwaysRiskGate` 全部走增强路径（成本上限对照）

增强校验的"修复"能力
--------------------
真正的干预不能只是"提前失败"，那只会把失败提前、并不会减少失败。
:class:`EnhancedValidator` 在执行前发现问题后会**修正参数**：
删掉非法过滤、裁剪越界窗口、放宽导致空结果的过滤条件。这样高风险任务
才有机会在不改变结论口径的前提下跑通。
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..semantic.catalog import DIM_VALUES, METRICS

#: 门控动作
ACTION_NORMAL = "normal"       # 常规路径
ACTION_ENHANCED = "enhanced"   # 强化校验路径

#: 单步最多允许多少次执行前探针（成本上限）
MAX_PROBES = 2


@dataclass
class RiskDecision:
    """一次风险判定。"""

    action: str = ACTION_NORMAL
    risk_score: float = 0.0
    threshold: float = 0.0
    reason: str = ""
    source: str = "none"
    #: 增强校验的强度：light / medium / full（None 表示用校验器默认强度）
    intensity: str | None = None

    @property
    def enhanced(self) -> bool:
        return self.action == ACTION_ENHANCED

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "risk_score": round(self.risk_score, 6),
            "threshold": round(self.threshold, 6),
            "reason": self.reason,
            "source": self.source,
            "intensity": self.intensity,
        }


class RiskGate(Protocol):
    """风险门控协议。"""

    def decide(self, features: dict) -> RiskDecision:
        ...


class AlwaysRiskGate:
    """所有任务都走增强路径 —— 成本上限对照。"""

    source = "always"

    def decide(self, features: dict) -> RiskDecision:
        return RiskDecision(
            action=ACTION_ENHANCED,
            risk_score=1.0,
            threshold=0.0,
            reason="始终启用增强校验",
            source=self.source,
        )


class RuleRiskGate:
    """固定规则门控：不训练模型，作为 4.5 的对照组。

    规则选取刻意保持"朴素但合理"：复杂任务、复杂 SQL、多维度归因、
    长窗口都判为高风险。它代表"不收集数据、只靠经验写阈值"的常见做法。
    """

    source = "rule"

    def __init__(
        self,
        *,
        complexity_threshold: float = 0.35,
        sql_length_threshold: int = 320,
        heavy_task_types: tuple[str, ...] = ("comprehensive_diagnosis", "risk_attribution"),
        threshold: float = 0.0,
    ):
        self.complexity_threshold = complexity_threshold
        self.sql_length_threshold = sql_length_threshold
        self.heavy_task_types = heavy_task_types
        self.threshold = threshold

    def decide(self, features: dict) -> RiskDecision:
        reasons: list[str] = []
        score = 0.0

        complexity = float(features.get("task_complexity_score") or 0.0)
        if complexity >= self.complexity_threshold:
            score += 0.4
            reasons.append(f"任务复杂度 {complexity:.2f} ≥ {self.complexity_threshold}")

        sql_length = float(features.get("sql_length") or 0.0)
        if sql_length >= self.sql_length_threshold:
            score += 0.3
            reasons.append(f"SQL 长度 {sql_length:.0f} ≥ {self.sql_length_threshold}")

        task_type = str(features.get("task_type") or "")
        if task_type in self.heavy_task_types:
            score += 0.3
            reasons.append(f"任务类型 {task_type} 属于重型链路")

        dims = float(features.get("n_dimensions") or 0.0)
        if dims >= 2:
            score += 0.2
            reasons.append(f"维度数 {dims:.0f} ≥ 2")

        action = ACTION_ENHANCED if score >= self.threshold and reasons else ACTION_NORMAL
        return RiskDecision(
            action=action,
            risk_score=min(score, 1.0),
            threshold=self.threshold,
            reason="；".join(reasons) if reasons else "未命中固定规则",
            source=self.source,
        )


class ModelRiskGate:
    """ML 模型门控：输出失败概率，超过阈值走增强路径。"""

    source = "model"

    def __init__(
        self,
        model: Any,
        threshold: float = 0.5,
        *,
        encoder: Any | None = None,
        feature_order: list[str] | None = None,
    ):
        self.model = model
        self.threshold = threshold
        #: 训练时的编码器；推理必须用同一套变换，否则列数对不上会静默出错
        self.encoder = encoder
        self.feature_order = feature_order

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        threshold: float = 0.5,
    ) -> ModelRiskGate:
        """从磁盘加载训练好的模型包。

        模型包是一个 JSON，内含编码器参数、阈值与以 base64 编码的模型对象。
        """
        from .modeling import FeatureEncoder

        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = _decode_model(payload["model_b64"])
        encoder = FeatureEncoder(
            payload.get("numeric") or [],
            payload.get("categorical") or [],
            payload.get("categories") or {},
        )
        gate = cls(
            model,
            threshold=float(payload.get("threshold", threshold)),
            encoder=encoder,
        )
        gate.feature_order = list(payload.get("feature_order") or [])
        return gate

    def decide(self, features: dict) -> RiskDecision:
        try:
            if self.encoder is not None:
                # 用 DataFrame 传入，列名与训练时一致，避免 sklearn 告警
                matrix = self.encoder.transform_frame(features)
            else:
                import numpy as np

                order = self.feature_order or sorted(features)
                matrix = np.array([[float(features.get(name, 0.0)) for name in order]])
            score = float(self.model.predict_proba(matrix)[0][1])
        except Exception as exc:  # noqa: BLE001 - 模型异常时退回常规路径
            return RiskDecision(
                action=ACTION_NORMAL,
                risk_score=0.0,
                threshold=self.threshold,
                reason=f"模型不可用，回退常规路径：{exc}",
                source="fallback",
            )
        action = ACTION_ENHANCED if score >= self.threshold else ACTION_NORMAL
        return RiskDecision(
            action=action,
            risk_score=score,
            threshold=self.threshold,
            reason=f"模型失败概率 {score:.3f} {'≥' if action == ACTION_ENHANCED else '<'} 阈值 {self.threshold}",
            source=self.source,
        )


def _decode_model(blob: str) -> Any:
    import base64
    import pickle

    return pickle.loads(base64.b64decode(blob))


# ---------------------------------------------------------------------------
# 执行前验证
# ---------------------------------------------------------------------------
@dataclass
class Defect:
    """执行前发现的一个问题。"""

    kind: str
    detail: str
    fixable: bool = False
    fix: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "detail": self.detail,
            "fixable": self.fixable,
            "fix": dict(self.fix),
        }


@dataclass
class PreCheckResult:
    """执行前验证的结果。"""

    defects: list[Defect] = field(default_factory=list)
    fixed_arguments: dict = field(default_factory=dict)
    probes_used: int = 0
    changed: bool = False
    intensity: str = "full"

    @property
    def has_defect(self) -> bool:
        return bool(self.defects)

    def to_dict(self) -> dict:
        return {
            "defects": [d.to_dict() for d in self.defects],
            "probes_used": self.probes_used,
            "changed": self.changed,
            "intensity": self.intensity,
        }


class EnhancedValidator:
    """执行前强化校验：Schema 检查 + 参数校验 + 空结果探针。

    所有检查都在**执行之前**完成，且尽量给出可修复的结论。

    ``intensity`` 控制校验强度，用于 4.5 的动态验证：

    - ``light``   只做静态参数 / Schema 检查，零额外查询；
    - ``medium`` 加上存在性探针（一条 COUNT 查询）；
    - ``full``    再加上 SQL 预检（实际跑一次带 LIMIT 的查询）。

    按置信度分档的意义在于：低置信度时不必付出探针与预检的代价，
    高置信度时则值得把最贵的检查也做上。
    """

    INTENSITY_LIGHT = "light"
    INTENSITY_MEDIUM = "medium"
    INTENSITY_FULL = "full"

    def __init__(
        self,
        db_path: Path | str,
        *,
        max_probes: int = MAX_PROBES,
        intensity: str = INTENSITY_FULL,
    ):
        self.db_path = Path(db_path)
        self.max_probes = max_probes
        self.intensity = intensity

    # ------------------------------------------------------------------
    def inspect(
        self,
        tool_name: str,
        arguments: dict,
        *,
        data_start: str,
        data_end: str,
        metric_id: str = "",
        intensity: str | None = None,
    ) -> PreCheckResult:
        """检查并尽可能修复该次工具调用的参数。"""
        level = intensity or self.intensity
        result = PreCheckResult()
        result.intensity = level
        args = dict(arguments or {})
        # 数据范围随参数一起传递，供裁剪类修复使用
        args["_data_start"] = data_start
        args["_data_end"] = data_end

        defects = self._check_filters(tool_name, args, metric_id)
        defects += self._check_metric(tool_name, args)
        defects += self._check_window(tool_name, args, data_start, data_end)
        result.defects = defects

        # 应用可修复项
        for defect in defects:
            if not defect.fixable:
                continue
            args = self._apply_fix(args, defect)
            result.changed = True

        # 空结果探针：只在参数修复之后再探，避免重复探针
        if level in (self.INTENSITY_MEDIUM, self.INTENSITY_FULL) and self._needs_probe(tool_name, args):
            probe_defect, used = self._probe_empty(tool_name, args, data_start, data_end)
            result.probes_used = used
            if probe_defect is not None:
                result.defects.append(probe_defect)
                if probe_defect.fixable:
                    relaxed = self.relax_filters(
                        args, data_start, data_end, tool_name=tool_name
                    )
                    if relaxed is not None:
                        args = relaxed
                        result.changed = True

        # 执行前 SQL 验证：参数正确不代表 SQL 一定能跑通。
        # 用只读连接实际执行一次（带 LIMIT），语法错 / Schema 不匹配会在此暴露。
        if level == self.INTENSITY_FULL and self._needs_sql_check(tool_name, args):
            sql_defect, used = self._check_sql(tool_name, args, data_start, data_end)
            result.probes_used += used
            if sql_defect is not None:
                result.defects.append(sql_defect)
                if sql_defect.fixable:
                    fallback = self._fallback_arguments(tool_name, args)
                    if fallback is not None:
                        args = fallback
                        result.changed = True

        # 内部字段不传给工具
        for key in ("_data_start", "_data_end", "_tool_name"):
            args.pop(key, None)
        result.fixed_arguments = args
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _check_filters(tool_name: str, args: dict, metric_id: str) -> list[Defect]:
        defects: list[Defect] = []
        filters = args.get("filters")
        if not isinstance(filters, dict) or not filters:
            return defects

        metric = METRICS.get(metric_id) if metric_id else None
        for key, value in list(filters.items()):
            if key not in DIM_VALUES:
                defects.append(
                    Defect(
                        kind="unknown_filter_dimension",
                        detail=f"过滤维度 {key} 不在语义层白名单内",
                        fixable=True,
                        fix={"drop_filter": key},
                    )
                )
                continue
            allowed = DIM_VALUES[key]
            if value not in allowed:
                defects.append(
                    Defect(
                        kind="unknown_filter_value",
                        detail=f"过滤取值 {key}={value} 不在维度取值集合内",
                        fixable=True,
                        fix={"drop_filter": key},
                    )
                )
                continue
            if metric is not None and key not in metric.dimensions:
                defects.append(
                    Defect(
                        kind="unsupported_filter_dimension",
                        detail=f"指标 {metric.metric_id} 不支持过滤维度 {key}",
                        fixable=True,
                        fix={"drop_filter": key},
                    )
                )
        return defects

    @staticmethod
    def _check_metric(tool_name: str, args: dict) -> list[Defect]:
        metric_id = str(args.get("metric_id") or "")
        if not metric_id or metric_id not in METRICS:
            return []
        metric = METRICS[metric_id]
        if tool_name in ("analyze_trend", "detect_anomaly") and metric.computation == "python":
            return [
                Defect(
                    kind="unsupported_operation",
                    detail=f"指标 {metric.metric_name} 由 Python 计算，不能走时序工具",
                    fixable=False,
                )
            ]
        return []

    @staticmethod
    def _check_window(tool_name: str, args: dict, data_start: str, data_end: str) -> list[Defect]:
        defects: list[Defect] = []
        start = str(args.get("start") or "")
        end = str(args.get("end") or "")
        for label, value in (("start", start), ("end", end)):
            if value and not _is_month(value):
                defects.append(
                    Defect(
                        kind="invalid_month",
                        detail=f"{label}={value} 不是合法 YYYY-MM",
                        fixable=True,
                        fix={"clamp_window": True},
                    )
                )
        if start and end and start > end:
            defects.append(
                Defect(
                    kind="inverted_window",
                    detail=f"时间窗 {start} ~ {end} 起止颠倒",
                    fixable=True,
                    fix={"clamp_window": True},
                )
            )
            return defects
        if start and end and data_start and data_end:
            if end < data_start or start > data_end:
                defects.append(
                    Defect(
                        kind="window_out_of_range",
                        detail=f"时间窗 {start} ~ {end} 完全落在数据范围 {data_start} ~ {data_end} 之外",
                        fixable=True,
                        fix={"clamp_window": True},
                    )
                )

        # 归因类工具：基期与当期重叠会让归因恒等式失去意义，
        # 工具内部会直接报错。执行前就能看出并修正。
        base_start = str(args.get("base_start") or "")
        base_end = str(args.get("base_end") or "")
        current_start = str(args.get("current_start") or "")
        current_end = str(args.get("current_end") or "")
        if base_start and base_end and current_start and current_end:
            if base_end >= current_start:
                defects.append(
                    Defect(
                        kind="overlapping_windows",
                        detail=(
                            f"基期 {base_start}~{base_end} 与当期 {current_start}~{current_end} 重叠，"
                            "归因分解将失去意义"
                        ),
                        fixable=True,
                        fix={"fix_overlap": True},
                    )
                )
            elif base_start < data_start and data_start:
                defects.append(
                    Defect(
                        kind="window_out_of_range",
                        detail=f"基期 {base_start}~{base_end} 早于数据起点 {data_start}",
                        fixable=True,
                        fix={"clamp_window": True},
                    )
                )
        return defects

    @staticmethod
    def _apply_fix(args: dict, defect: Defect) -> dict:
        args = dict(args)
        if "drop_filter" in defect.fix:
            filters = dict(args.get("filters") or {})
            filters.pop(defect.fix["drop_filter"], None)
            args["filters"] = filters
        if "drop_dimension" in defect.fix:
            dimensions = list(args.get("dimensions") or [])
            if defect.fix["drop_dimension"] in dimensions:
                dimensions.remove(defect.fix["drop_dimension"])
            args["dimensions"] = dimensions
        if defect.fix.get("clamp_window"):
            # 裁剪到数据范围，而不是直接删掉：删掉会让工具拿到缺失参数，
            # 反而把一个可修复的问题变成新的失败。
            data_start = str(args.get("_data_start") or "")
            data_end = str(args.get("_data_end") or "")
            for start_key, end_key in (
                ("start", "end"),
                ("base_start", "base_end"),
                ("current_start", "current_end"),
            ):
                start = str(args.get(start_key) or "")
                end = str(args.get(end_key) or "")
                if start and end and data_start and data_end:
                    # 窗口整体在数据范围之外：整体平移到数据范围内，
                    # 保持窗口长度不变
                    if end < data_start:
                        span = max(_month_span(start, end), 1)
                        new_end = data_start
                        new_start = _shift_month(new_end, -(span - 1))
                        args[start_key] = new_start
                        args[end_key] = new_end
                        continue
                    if start > data_end:
                        span = max(_month_span(start, end), 1)
                        new_start = data_end
                        new_end = _shift_month(new_start, span - 1)
                        args[start_key] = new_start
                        args[end_key] = new_end
                        continue
                if start and data_start and start < data_start:
                    args[start_key] = data_start
                if end and data_end and end > data_end:
                    args[end_key] = data_end
                if start and end and start > end:
                    args[start_key] = end
        if defect.fix.get("fix_overlap"):
            # 把基期整体前移到当期之前，保持基期长度不变
            base_start = str(args.get("base_start") or "")
            base_end = str(args.get("base_end") or "")
            current_start = str(args.get("current_start") or "")
            if base_start and base_end and current_start and base_end >= current_start:
                try:
                    span = _month_span(base_start, base_end)
                    shifted_end = _shift_month(current_start, -1)
                    shifted_start = _shift_month(shifted_end, -(span - 1))
                    args["base_start"] = shifted_start
                    args["base_end"] = shifted_end
                except ValueError:
                    pass
        return args

    # ------------------------------------------------------------------
    @staticmethod
    def _needs_probe(tool_name: str, args: dict) -> bool:
        return tool_name in (
            "query_metric",
            "analyze_trend",
            "detect_anomaly",
            "attribute_risk_change",
            "rank_risky_customers",
            "get_concentration",
        )

    @staticmethod
    def _needs_sql_check(tool_name: str, args: dict) -> bool:
        """需要执行前实际验证 SQL 的工具。"""
        return tool_name in (
            "query_metric",
            "analyze_trend",
            "detect_anomaly",
            "attribute_risk_change",
            "rank_risky_customers",
            "get_concentration",
        )

    def _check_sql(
        self,
        tool_name: str,
        args: dict,
        data_start: str,
        data_end: str,
    ) -> tuple[Defect | None, int]:
        """执行前验证 SQL 能否跑通。

        用只读连接真实执行一次（外层套 LIMIT 1，避免全量扫描）。
        语法错误与 Schema 不匹配会在此暴露，而不是等到正式执行时失败。
        """
        from .preview import planned_sql_plan

        plan = planned_sql_plan(
            tool_name, args, data_start=data_start, data_end=data_end
        )
        if plan is None:
            return None, 0
        probe_sql = f"SELECT * FROM (\n{plan.sql}\n) AS _precheck LIMIT 1"
        try:
            conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
            try:
                conn.execute(probe_sql, plan.params).fetchone()
            finally:
                conn.close()
        except sqlite3.Error as exc:
            message = str(exc).lower()
            if "no such column" in message or "no such table" in message:
                kind = "schema_mismatch"
            elif "syntax error" in message:
                kind = "sql_syntax"
            else:
                kind = "sql_execution_error"
            return (
                Defect(
                    kind=kind,
                    detail=f"执行前 SQL 验证失败：{exc}",
                    fixable=True,
                    fix={"fallback": True},
                ),
                1,
            )
        return None, 1

    @staticmethod
    def _fallback_arguments(tool_name: str, args: dict) -> dict | None:
        """降级策略：SQL 跑不通时，退回到更简单、必定可跑的形式。

        - query_metric：去掉维度聚合，退回单值查询；
        - analyze_trend / detect_anomaly：退回不带过滤条件的查询；
        - attribute_risk_change：退回只按第一个维度拆分；
        - 其余工具：去掉全部过滤条件。
        """
        fallback = dict(args)
        if tool_name == "query_metric":
            fallback["dimensions"] = []
            fallback["mode"] = "scalar"
            fallback["filters"] = {}
        elif tool_name in ("analyze_trend", "detect_anomaly"):
            fallback["filters"] = {}
        elif tool_name == "attribute_risk_change":
            dimensions = list(args.get("dimensions") or [])
            fallback["dimensions"] = dimensions[:1]
            fallback["filters"] = {}
        else:
            fallback["filters"] = {}
        return fallback

    def _probe_empty(
        self,
        tool_name: str,
        args: dict,
        data_start: str,
        data_end: str,
    ) -> tuple[Defect | None, int]:
        """执行前探针：确认查询是否真的能取到数据。

        SQL 与绑定参数一起从 :func:`planned_sql_plan` 取，保证探针复现的
        就是工具真正会执行的那条查询。
        """
        from .preview import planned_sql_plan

        plan = planned_sql_plan(
            tool_name, args, data_start=data_start, data_end=data_end
        )
        if plan is None:
            return None, 0
        count_sql = f"SELECT COUNT(*) AS n FROM (\n{plan.sql}\n)"
        try:
            conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
            try:
                row = conn.execute(count_sql, plan.params).fetchone()
            finally:
                conn.close()
        except Exception:  # noqa: BLE001 - 探针失败不算缺陷
            return None, 1

        count = int(row[0]) if row and row[0] is not None else 0
        if count > 0:
            return None, 1
        return (
            Defect(
                kind="empty_result",
                detail="执行前探针显示该查询将返回 0 行",
                fixable=True,
                fix={"relax_filters": True},
            ),
            1,
        )

    def relax_filters(
        self,
        arguments: dict,
        data_start: str = "",
        data_end: str = "",
        tool_name: str = "",
    ) -> dict | None:
        """放宽过滤条件：逐个丢弃过滤项，直到探针能取到数据。

        丢弃顺序按「过滤越具体越先丢」：先丢维度类过滤（region/industry），
        再丢评级这类，最后才动窗口。返回 None 表示无法通过放宽修复。
        """
        args = dict(arguments or {})
        filters = dict(args.get("filters") or {})
        if not filters:
            return None

        def specificity(key: str) -> int:
            if key in ("region", "industry", "customer_type", "channel"):
                return 0
            if key == "credit_rating":
                return 1
            return 2

        ordered = sorted(filters, key=lambda k: (specificity(k), k))
        for key in ordered:
            trial = dict(args)
            trial_filters = dict(filters)
            trial_filters.pop(key, None)
            trial["filters"] = trial_filters
            defect, _ = self._probe_empty(tool_name, trial, data_start, data_end)
            if defect is None:
                return trial
        return None


def _is_month(value: str) -> bool:
    if len(value) != 7 or value[4] != "-":
        return False
    try:
        year, month = int(value[:4]), int(value[5:])
    except ValueError:
        return False
    return 1 <= month <= 12 and 1900 <= year <= 2999


def _shift_month(month: str, delta: int) -> str:
    """月份偏移。"""
    from ..utils import shift_month

    return shift_month(month, delta)


def _month_span(start: str, end: str) -> int:
    """闭区间月份数。"""
    from ..utils import month_range

    return len(month_range(start, end))
