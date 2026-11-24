"""趋势分析：环比、同比、移动平均、变点检测。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def moving_average(series: pd.Series, window: int = 3) -> pd.Series:
    return series.astype(float).rolling(window=window, min_periods=1).mean()


def summarize(df: pd.DataFrame, value_col: str = "value", period_col: str = "period") -> dict:
    """输出趋势摘要：首末值、变化幅度、极值、方向。"""
    if df.empty:
        return {}
    data = df.sort_values(period_col).dropna(subset=[value_col])
    if data.empty:
        return {}
    values = data[value_col].astype(float).to_numpy()
    periods = data[period_col].astype(str).tolist()
    first, latest = float(values[0]), float(values[-1])
    change = latest - first
    pct_change = change / first if first else float("nan")

    if abs(change) < 1e-9:
        direction = "持平"
    elif change > 0:
        direction = "上升"
    else:
        direction = "下降"

    max_idx = int(np.argmax(values))
    min_idx = int(np.argmin(values))
    return {
        "first_period": periods[0],
        "latest_period": periods[-1],
        "first": first,
        "latest": latest,
        "average": float(values.mean()),
        "change": change,
        "pct_change": pct_change,
        "direction": direction,
        "max_value": float(values[max_idx]),
        "max_period": periods[max_idx],
        "min_value": float(values[min_idx]),
        "min_period": periods[min_idx],
        "volatility": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def detect_change_points(
    df: pd.DataFrame,
    value_col: str = "value",
    period_col: str = "period",
    window: int = 3,
    z_threshold: float = 2.5,
) -> list[dict]:
    """基于滚动基线与 MAD 稳健 Z 分数的变点检测。"""
    if len(df) <= window:
        return []
    data = df.sort_values(period_col).dropna(subset=[value_col])
    if len(data) <= window:
        return []
    values = data[value_col].astype(float).to_numpy()
    periods = data[period_col].astype(str).tolist()

    points: list[dict] = []
    for idx in range(window, len(values)):
        baseline = values[idx - window : idx]
        median = float(np.median(baseline))
        mad = float(np.median(np.abs(baseline - median)))
        sigma = 1.4826 * mad
        if sigma <= 1e-12:
            sigma = max(float(np.std(baseline, ddof=1)), 1e-12)
        z = (values[idx] - median) / sigma
        if abs(z) >= z_threshold:
            points.append(
                {
                    "period": periods[idx],
                    "value": float(values[idx]),
                    "baseline": median,
                    "z_score": float(z),
                    "change": float(values[idx] - median),
                    "direction": "上升" if z > 0 else "下降",
                }
            )
    return points


def period_over_period(
    df: pd.DataFrame, value_col: str = "value", period_col: str = "period"
) -> pd.DataFrame:
    """环比（相邻期变化）与变化率。"""
    data = df.sort_values(period_col).copy()
    data["prev_value"] = data[value_col].shift(1)
    data["mom_change"] = data[value_col] - data["prev_value"]
    data["mom_pct"] = data["mom_change"] / data["prev_value"]
    return data
