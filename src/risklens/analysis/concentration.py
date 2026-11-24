"""集中度分析：HHI、CRn、份额迁移。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def hhi(shares) -> float:
    """Herfindahl-Hirschman Index，份额为 0~1，结果 0~10000。"""
    arr = np.asarray(list(shares), dtype=float)
    if arr.size == 0:
        return 0.0
    arr = arr / arr.sum() if arr.sum() > 0 else arr
    return float(np.sum(arr**2) * 10_000)


def cr_n(shares, n: int = 3) -> float:
    arr = np.sort(np.asarray(list(shares), dtype=float))[::-1]
    if arr.size == 0:
        return 0.0
    total = arr.sum()
    return float(arr[:n].sum() / total) if total > 0 else 0.0


def level(value: float) -> str:
    if value < 1500:
        return "低集中"
    if value < 2500:
        return "中度集中"
    return "高度集中"


def concentration_summary(
    current: pd.DataFrame, base: pd.DataFrame | None = None, dim: str = "dimension"
) -> dict:
    """输入列：dimension, amount。输出 HHI、CR3 及与基期的变化。"""
    cur = current.copy()
    total = cur["amount"].sum()
    cur["share"] = cur["amount"] / total if total > 0 else 0.0
    cur = cur.sort_values("share", ascending=False).reset_index(drop=True)

    result = {
        "hhi": hhi(cur["share"]),
        "cr3": cr_n(cur["share"], 3),
        "top_dimension": str(cur.iloc[0][dim]) if len(cur) else "",
        "top_share": float(cur.iloc[0]["share"]) if len(cur) else 0.0,
        "top3": [
            {"dimension": str(row[dim]), "share": float(row["share"])}
            for _, row in cur.head(3).iterrows()
        ],
        "shares": cur[[dim, "amount", "share"]].to_dict("records"),
        "delta_hhi": 0.0,
        "delta_top_share": 0.0,
    }
    result["level"] = level(result["hhi"])

    if base is not None and not base.empty:
        b = base.copy()
        b_total = b["amount"].sum()
        b["share"] = b["amount"] / b_total if b_total > 0 else 0.0
        result["base_hhi"] = hhi(b["share"])
        result["delta_hhi"] = result["hhi"] - result["base_hhi"]
        result["base_top_share"] = float(b["share"].max()) if len(b) else 0.0
        result["delta_top_share"] = result["top_share"] - result["base_top_share"]

        merged = cur[[dim, "share"]].rename(columns={"share": "current_share"}).merge(
            b[[dim, "share"]].rename(columns={"share": "base_share"}), on=dim, how="outer"
        ).fillna(0.0)
        merged["delta_share"] = merged["current_share"] - merged["base_share"]
        result["share_shift"] = (
            merged.sort_values("delta_share", ascending=False).to_dict("records")
        )
    return result
