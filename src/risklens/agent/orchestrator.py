"""RiskLensAgent：对外统一入口。"""
from __future__ import annotations

from pathlib import Path

from ..config import DB_PATH, REPORTS_DIR
from ..tracing import TraceRecorder
from .executor import AgentExecutor
from .planner import Planner
from .state import AgentResult


class RiskLensAgent:
    """信贷风险分析智能体。

    用法::

        agent = RiskLensAgent()
        result = agent.ask("华东地区最近三个月逾期率为什么上升？")
        print(result.summary())
    """

    def __init__(
        self,
        db_path: Path | str = DB_PATH,
        reports_dir: Path | str = REPORTS_DIR,
        planner_mode: str = "auto",
        recorder: TraceRecorder | None = None,
        risk_model: Path | str | None = None,
        risk_threshold: float | None = None,
    ):
        """构造智能体。

        ``risk_model`` 指向训练好的失败预测**安全制品**（``failure-study train`` 产出）。
        提供后，高风险任务会自动进入强化校验路径（4.5 动态干预）；
        不提供则行为与原来完全一致。

        显式提供的模型文件若非法（旧 pickle、版本不符、结构损坏、超大），
        加载直接失败并抛出 ``ModelArtifactError``，不会静默禁用门控。
        """
        risk_gate = None
        validator = None
        if risk_model is not None:
            from ..failure.intervention import EnhancedValidator, ModelRiskGate

            risk_gate = ModelRiskGate.from_file(risk_model, threshold=risk_threshold)
            validator = EnhancedValidator(db_path)

        self.executor = AgentExecutor(
            db_path=db_path,
            reports_dir=reports_dir,
            planner=Planner(mode=planner_mode),
            recorder=recorder,
            risk_gate=risk_gate,
            validator=validator,
        )

    def ask(
        self,
        question: str,
        *,
        write_report: bool = True,
        planner_mode: str | None = None,
    ) -> AgentResult:
        return self.executor.run(
            question, write_report=write_report, planner_mode=planner_mode
        )
