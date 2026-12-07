"""请求级共享截止时间。

设计目标
--------
整个请求**只创建一个** :class:`Deadline`，从请求入口开始计时，Planner、
工具、SQL、验证、图表与报告阶段共享同一份剩余预算。

关键约束（对应 Batch 1B）：

- 使用单调时钟，测试可注入；不依赖真实等待。
- Retry / Replan 不重置总预算，单步预算取「单步配置」与「剩余时间」的较小值。
- 剩余时间耗尽后不得开始新工作，:meth:`Deadline.check` 抛出
  :class:`DeadlineExpired`。

这不是「调用前看一眼钟表」：SQL 层会通过 :func:`risklens.db.deadline_scope`
读取同一个 Deadline，并在查询执行过程中响应取消。
"""
from __future__ import annotations

import time
from collections.abc import Callable


class DeadlineExpired(RuntimeError):
    """请求级截止时间耗尽。"""

    error_type = "deadline_exceeded"

    def __init__(self, stage: str, elapsed: float, budget: float):
        self.stage = stage
        self.elapsed = elapsed
        self.budget = budget
        super().__init__(
            f"任务截止时间已耗尽（阶段 {stage}，已用 {elapsed:.3f}s / 预算 {budget:.3f}s）"
        )


class Deadline:
    """请求级截止时间。

    :param budget_seconds: 请求总预算（秒），必须为正数。
    :param clock: 单调时钟，默认 ``time.monotonic``；测试注入假时钟。
    """

    def __init__(
        self,
        budget_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        if budget_seconds is None or float(budget_seconds) <= 0:
            raise ValueError("截止时间预算必须为正数")
        self.budget_seconds = float(budget_seconds)
        self._clock = clock
        self._started_at = float(clock())

    # ------------------------------------------------------------------
    @property
    def started_at(self) -> float:
        return self._started_at

    def elapsed(self) -> float:
        return max(0.0, float(self._clock()) - self._started_at)

    def remaining(self) -> float:
        return max(0.0, self.budget_seconds - self.elapsed())

    def is_expired(self) -> bool:
        return self.remaining() <= 0.0

    def child_timeout(self, configured_timeout: float | None) -> float:
        """单步预算 = min(配置值, 剩余时间)。

        配置为 ``None`` 或非正数时直接使用剩余时间。
        """
        remaining = self.remaining()
        if configured_timeout is None or float(configured_timeout) <= 0:
            return remaining
        return min(float(configured_timeout), remaining)

    def check(self, stage: str = "step") -> None:
        """剩余时间不足时抛出 :class:`DeadlineExpired`。"""
        if self.is_expired():
            raise DeadlineExpired(stage, self.elapsed(), self.budget_seconds)

    def to_dict(self) -> dict:
        return {
            "budget_seconds": round(self.budget_seconds, 3),
            "elapsed_seconds": round(self.elapsed(), 3),
            "remaining_seconds": round(self.remaining(), 3),
        }
