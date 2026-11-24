"""证据验证工具：调用独立 Python 校验逻辑核对结论。"""
from __future__ import annotations

from ..analysis.validation import validate_analysis
from .base import BaseTool
from .schemas import ToolContext, ToolResult


class VerifyEvidenceTool(BaseTool):
    name = "verify_evidence"
    description = "核对数值、口径、时间窗口、归因恒等式与证据覆盖"
    input_schema = {
        "type": "object",
        "properties": {
            "findings": {"type": "array"},
            "plan": {"type": "object"},
        },
        "additionalProperties": False,
    }

    def run(self, arguments: dict, context: ToolContext) -> ToolResult:
        findings = list(arguments.get("findings") or [])
        plan = arguments.get("plan") or {}
        result = validate_analysis(
            findings=findings,
            evidence=context.evidence,
            plan=plan,
            data_start=context.data_start,
            data_end=context.data_end,
        )
        data = result.to_dict()
        return ToolResult(
            tool_name=self.name,
            success=result.status != "failed",
            data=data,
            error=None if result.status != "failed" else "证据校验未通过",
            error_type=None if result.status != "failed" else "validation_failed",
            evidence_ids=[],
        )
