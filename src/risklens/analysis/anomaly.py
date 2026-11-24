"""异常诊断：稳健 Z 分数、EWMA 控制图、异常区间标记。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def robust_zscore(values: np.ndarray | pd.Series) -> np.ndarray:
    """基于中位数与 MAD 的稳健 Z 分数，抗离群点干扰。"""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    median = np.median(arr)
    mad = np.median(np.abs(arr - median))
    sigma = 1.4826 * mad
    if sigma <= 1e-12:
        sigma = max(float(np.std(arr, ddof=1)) if len(arr) > 1 else 1e-12, 1e-12)
    return (arr - median) / sigma


def flag_anomalies(
    df: pd.DataFrame,
    value_col: str = "value",
    period_col: str = "period",
    threshold: float = 2.5,
) -> pd.DataFrame:
    """在时间序列上标记异常点。"""
    data = df.sort_values(period_col).copy()
    data["robust_z"] = robust_zscore(data[value_col])
    data["is_anomaly"] = data["robust_z"].abs() >= threshold
    return data


def ewma_control_chart(
    df: pd.DataFrame,
    value_col: str = "value",
    period_col: str = "period",
    span: int = 4,
    k: float = 3.0,
) -> pd.DataFrame:
    """EWMA 控制图：捕捉均值漂移。"""
    data = df.sort_values(period_col).copy()
    values = data[value_col].astype(float)
    lam = 2.0 / (span + 1.0)
    ewma = values.ewm(span=span, adjust=False).mean()
    sigma = values.std(ddof=1)
    if pd.isna(sigma) or sigma <= 1e-12:
        sigma = 1e-12
    limit = k * sigma * np.sqrt(lam / (2 - lam))
    data["ewma"] = ewma
    data["ucl"] = ewma.mean() + limit
    data["lcl"] = ewma.mean() - limit
    data["out_of_control"] = (ewma > data["ucl"]) | (ewma < data["lcl"])
    return data


def anomaly_summary(
    df: pd.DataFrame,
    value_col: str = "value",
    period_col: str = "period",
    threshold: float = 2.5,
) -> list[dict]:
    """输出异常点明细（按偏离程度排序）。"""
    flagged = flag_anomalies(df, value_col, period_col, threshold)
    rows = flagged[flagged["is_anomaly"]].copy()
    rows["abs_z"] = rows["robust_z"].abs()
    rows = rows.sort_values("abs_z", ascending=False)
    return [
        {
            "period": str(row[period_col]),
            "value": float(row[value_col]),
            "robust_z": float(row["robust_z"]),
            "direction": "高于基线" if row["robust_z"] > 0 else "低于基线",
        }
        for _, row in rows.iterrows()
    ]
