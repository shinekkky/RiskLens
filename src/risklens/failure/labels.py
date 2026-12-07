"""4.3 标签设计：三个互不等价的失败标签。

4.3 提出的六个问题，本模块给出明确答案：

============================  ==========================================
问题                          答案
============================  ==========================================
什么叫失败                    任务未能在预算内产出通过证据校验的结论
失败是否包括 SQL 语法错误     **包括**（sql_syntax 归入执行失败）
执行超时是否算失败            **算**（timeout 归入执行失败）
返回结果错误是否算失败        不算「执行失败」，但算「结果质量不合格」
重试后成功是否算失败          首次执行失败=是；最终任务失败=否
标签观察窗口有多长            观察窗 = 单次任务执行全过程（含重试与恢复）
============================  ==========================================

三个标签的区别
--------------
1. ``first_attempt_failed`` 首次执行失败：任务的**第一次**工具执行即失败。
   衡量「一上来就踩坑」，是风险预测最贴近的监督信号。
2. ``final_task_failed`` 最终任务失败：经过重试 / 重规划后任务仍以失败告终。
   衡量「最终交付是否失败」，与恢复策略强相关。
3. ``quality_failed`` 结果质量不合格：任务状态非 failed，但结论没通过证据
   校验（覆盖率不足、有无法复算的 claim）。执行"成功"不等于结论可用。

三者不是同一概念：一次任务可以 first_attempt_failed=1 而
final_task_failed=0（重试救回来了），也可以 final_task_failed=0 而
quality_failed=1（跑完了但结论不可信）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

#: 计入「执行失败」的错误类型。sql_syntax 与 timeout 明确计入（见 4.3）。
EXECUTION_FAILURE_ERROR_TYPES: frozenset[str] = frozenset(
    {
        "metric_not_found",
        "empty_data",
        "schema_mismatch",
        "permission_denied",
        "unsupported_operation",
        "timeout",
        "query_error",
        "tool_failure",
        "sql_syntax",
        "budget_exceeded",
    }
)

#: 标签列（写入数据集 CSV）
LABEL_COLUMNS: list[str] = [
    "task_id",
    "step_id",
    "task_type",
    "metric_id",
    "tool_name",
    "step_index",
    # 步骤级结果
    "step_status",
    "step_error_type",
    "step_latency_ms",
    "step_row_count",
    "step_failed",
    # 任务级标签
    "first_attempt_failed",
    "final_task_failed",
    "quality_failed",
    # 辅助
    "task_status",
    "retry_count",
    "recovery_used",
    "validation_status",
    "evidence_coverage",
    "unsupported_claims",
]


#: 真正会执行 SQL 的工具。纯元数据工具（get_metric/get_schema）几乎不会失败，
#: 把它算进"首次执行"会让该标签退化为恒 0。
SQL_EXECUTING_TOOLS: frozenset[str] = frozenset(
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


@dataclass
class TaskLabels:
    """一个任务上的三个标签。"""

    task_id: str
    first_attempt_failed: bool = False
    final_task_failed: bool = False
    quality_failed: bool = False
    task_status: str = ""
    retry_count: int = 0
    recovery_used: bool = False
    validation_status: str = ""
    evidence_coverage: float = 0.0
    unsupported_claims: int = 0
    step_labels: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "first_attempt_failed": int(self.first_attempt_failed),
            "final_task_failed": int(self.final_task_failed),
            "quality_failed": int(self.quality_failed),
            "task_status": self.task_status,
            "retry_count": self.retry_count,
            "recovery_used": int(self.recovery_used),
            "validation_status": self.validation_status,
            "evidence_coverage": round(self.evidence_coverage, 6),
            "unsupported_claims": self.unsupported_claims,
        }


def step_labels(steps: list[dict]) -> list[dict]:
    """由 Trace 的步骤列表推导步骤级标签。

    ``steps`` 为按时间排序的 agent_steps 行，需含 status / error / attempt /
    tool_name / input_json 等字段。
    """
    labels: list[dict] = []
    for index, step in enumerate(steps):
        step_type = str(step.get("step_type") or "")
        if step_type not in ("tool", "planning", "validation"):
            continue
        status = str(step.get("status") or "")
        error = step.get("error")
        error_type = _classify(step)
        failed = int(status != "success" and bool(error))
        labels.append(
            {
                "step_id": step.get("step_id"),
                "task_id": step.get("task_id"),
                "step_type": step_type,
                "tool_name": step.get("tool_name") or "",
                "step_index": index,
                "step_status": status,
                "step_error_type": error_type or "",
                "step_latency_ms": float(step.get("latency_ms") or 0.0),
                "step_failed": failed,
                "step_retryable": int(
                    error_type in EXECUTION_FAILURE_ERROR_TYPES
                ),
            }
        )
    return labels


def _classify(step: dict) -> str:
    """从 Trace 行还原错误类型。

    Trace 只持久化了 error 文本，因此按错误信息关键字还原稳定类别；
    采集端（collector）会额外写入结构化 error_type，优先使用。
    """
    structured = step.get("error_type")
    if structured:
        return str(structured)
    error = str(step.get("error") or "")
    if not error:
        return ""
    lowered = error.lower()
    if "未授权表" in error or "只读" in error or "单条" in error or "禁止" in error:
        return "permission_denied"
    if "无数据" in error or "为空" in error or "无重叠" in error:
        return "empty_data"
    if "指标" in error and ("不存在" in error or "未定义" in error):
        return "metric_not_found"
    if "不支持" in error:
        return "unsupported_operation"
    if "无此列" in error or "no such column" in lowered:
        return "schema_mismatch"
    if "语法" in error or "syntax" in lowered:
        return "sql_syntax"
    if "超时" in error or "timeout" in lowered:
        return "timeout"
    if "步数" in error or "时间" in error:
        return "budget_exceeded"
    if "校验" in error:
        return "validation_failed"
    return "tool_failure"


def build_task_labels(
    task: dict,
    steps: list[dict],
    *,
    validation: dict | None = None,
) -> TaskLabels:
    """由任务行与步骤行推导三个任务级标签。

    观察窗 = 该任务的全部步骤（含重试与恢复记录），不做跨任务窗口对齐。
    """
    status = str(task.get("status") or "")
    task_id = str(task.get("task_id") or "")
    step_labels_ = step_labels(steps)

    # --- 标签 1：首次执行失败 ---
    # 取「首个执行 SQL 的工具」的第一次尝试是否失败。
    # - planning 是规划不是执行，不计入；
    # - get_metric / get_schema 只查目录、几乎不会失败，计入会让该标签退化为恒 0；
    # - 真实故障（SQL 语法、Schema 不匹配、超时、空结果）都发生在真正落库查询的那一步。
    execution_steps = [
        s
        for s in step_labels_
        if s["step_type"] == "tool" and s["tool_name"] in SQL_EXECUTING_TOOLS
    ]
    first_attempt_failed = False
    if execution_steps:
        first = execution_steps[0]
        first_attempt_failed = bool(first["step_failed"])

    # --- 标签 2：最终任务失败 ---
    # failed 明确算失败；partial 表示部分工具失败但仍有产出，单独统计，
    # 不并入 final_task_failed 以免与 quality_failed 混淆。
    final_task_failed = status == "failed"

    # --- 标签 3：结果质量不合格 ---
    validation = validation or {}
    validation_status = str(validation.get("status") or "")
    coverage = float(validation.get("evidence_coverage") or 0.0)
    unsupported = int(validation.get("unsupported_claims") or 0)
    quality_failed = int(
        not final_task_failed
        and (
            validation_status in ("partial", "failed")
            or unsupported > 0
            or (validation_status == "verified" and coverage < 0.999)
        )
    )

    retry_count = sum(1 for s in steps if int(s.get("attempt") or 1) > 1)
    recovery_used = any(str(s.get("step_type")) == "recovery" for s in steps)

    return TaskLabels(
        task_id=task_id,
        first_attempt_failed=first_attempt_failed,
        final_task_failed=final_task_failed,
        quality_failed=bool(quality_failed),
        task_status=status,
        retry_count=retry_count,
        recovery_used=recovery_used,
        validation_status=validation_status,
        evidence_coverage=coverage,
        unsupported_claims=unsupported,
        step_labels=step_labels_,
    )
