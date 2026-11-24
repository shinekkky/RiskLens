"""通用统计工具：只保留分析链路使用的基础分布与区间估计。

A/B 实验相关的两比例 Z 检验、Welch t 检验、Bootstrap、BH 校正与 SRM
已随 experiment 模块迁出，不再属于 RiskLens 的核心分析能力。
"""
from __future__ import annotations

import math
from statistics import NormalDist


def z_critical(alpha: float = 0.05) -> float:
    """标准正态分布双侧临界值。"""
    if not 0 < alpha < 1:
        raise ValueError("alpha 必须在 (0, 1) 之间")
    return NormalDist().inv_cdf(1 - alpha / 2)


def wilson_ci(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson 比例置信区间（小样本更稳健）。"""
    if n <= 0:
        return (0.0, 0.0)
    z = z_critical(alpha)
    p = x / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def relative_change(current: float, base: float) -> float:
    """相对变化；基期为 0 时返回 NaN。"""
    if base == 0:
        return float("nan")
    return (current - base) / base
