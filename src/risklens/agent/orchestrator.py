"""RiskLensAgent：对外统一入口。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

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
        recorder: Optional[TraceRecorder] = None,
    ):
        self.executor = AgentExecutor(
            db_path=db_path,
            reports_dir=reports_dir,
            planner=Planner(mode=planner_mode),
            recorder=recorder,
        )

    def ask(
        self,
        question: str,
        *,
        write_report: bool = True,
        planner_mode: Optional[str] = None,
    ) -> AgentResult:
        return self.executor.run(
            question, write_report=write_report, planner_mode=planner_mode
        )
