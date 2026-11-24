"""归因分析：比率变化的风险效应 / 结构效应 / 交互效应分解。

核心恒等式
----------
总比率变化 Δr = Σ(w_base·Δr)  +  Σ(r_base·Δw)  +  Σ(Δw·Δr)
                 风险效应          结构效应          交互效应

- 风险效应：同一客群内部风险恶化（存量风险上升）
- 结构效应：客群占比变化（新增业务向高风险客群倾斜）
- 交互效应：两者共同作用
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _aggregate(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    if group_col not in df.columns:
        raise KeyError(f"归因维度不存在：{group_col}")
    return df.groupby(group_col, as_index=False)[["num", "den"]].sum()


def decompose_rate_change(
    base: pd.DataFrame, current: pd.DataFrame, group_col: str
) -> pd.DataFrame:
    """对两个窗口的分组分子/分母做比率变化分解。"""
    b = _aggregate(base, group_col).rename(columns={"num": "num_base", "den": "den_base"})
    c = _aggregate(current, group_col).rename(columns={"num": "num_cur", "den": "den_cur"})
    merged = b.merge(c, on=group_col, how="outer").fillna(0.0)

    den_base_total = merged["den_base"].sum()
    den_cur_total = merged["den_cur"].sum()
    if den_base_total <= 0 or den_cur_total <= 0:
        raise ValueError("分母为 0，无法做比率分解")

    merged["base_share"] = merged["den_base"] / den_base_total
    merged["current_share"] = merged["den_cur"] / den_cur_total
    merged["base_rate"] = np.where(
        merged["den_base"] > 0, merged["num_base"] / merged["den_base"], 0.0
    )
    merged["current_rate"] = np.where(
        merged["den_cur"] > 0, merged["num_cur"] / merged["den_cur"], 0.0
    )
    merged["delta_rate"] = merged["current_rate"] - merged["base_rate"]

    merged["risk_effect"] = merged["base_share"] * merged["delta_rate"]
    merged["mix_effect"] = merged["base_rate"] * (
        merged["current_share"] - merged["base_share"]
    )
    merged["interaction"] = (
        merged["current_share"] - merged["base_share"]
    ) * merged["delta_rate"]
    merged["contribution"] = (
        merged["risk_effect"] + merged["mix_effect"] + merged["interaction"]
    )

    total_base_rate = merged["num_base"].sum() / den_base_total
    total_cur_rate = merged["num_cur"].sum() / den_cur_total
    total_delta = total_cur_rate - total_base_rate
    merged["contribution_share"] = (
        merged["contribution"] / total_delta if abs(total_delta) > 1e-12 else 0.0
    )
    merged.attrs["total_base_rate"] = float(total_base_rate)
    merged.attrs["total_current_rate"] = float(total_cur_rate)
    merged.attrs["total_delta"] = float(total_delta)

    return merged.sort_values("contribution", ascending=False).reset_index(drop=True)


def decompose_by_customer_group(
    base: pd.DataFrame, current: pd.DataFrame, group_col: str = "customer_type"
) -> pd.DataFrame:
    """将客户类型折叠为「新增客户 / 存量客户」后做分解。"""
    base = base.copy()
    current = current.copy()
    base[group_col] = np.where(base[group_col] == "新客", "新增客户", "存量客户")
    current[group_col] = np.where(current[group_col] == "新客", "新增客户", "存量客户")
    return decompose_rate_change(base, current, group_col)


def amount_contribution(
    base: pd.DataFrame,
    current: pd.DataFrame,
    group_col: str,
    value_col: str = "overdue_amount",
) -> pd.DataFrame:
    """金额增量的维度贡献（规模口径）。"""
    b = base.groupby(group_col, as_index=False)[value_col].sum().rename(
        columns={value_col: "base_amount"}
    )
    c = current.groupby(group_col, as_index=False)[value_col].sum().rename(
        columns={value_col: "current_amount"}
    )
    merged = b.merge(c, on=group_col, how="outer").fillna(0.0)
    merged["delta_amount"] = merged["current_amount"] - merged["base_amount"]
    total_delta = merged["delta_amount"].sum()
    merged["contribution_share"] = (
        merged["delta_amount"] / total_delta if abs(total_delta) > 1e-12 else 0.0
    )
    return merged.sort_values("delta_amount", ascending=False).reset_index(drop=True)


def industry_risk_premium(industry_rates: pd.DataFrame, rate_col: str = "current_rate") -> pd.DataFrame:
    """行业风险溢价 = 行业比率 - 整体比率。"""
    data = industry_rates.copy()
    overall = float(data["num_cur"].sum() / data["den_cur"].sum())
    data["risk_premium"] = data[rate_col] - overall
    return data.sort_values("risk_premium", ascending=False)


def top_risk_customers(
    customers: pd.DataFrame,
    high_risk_industries: list[str] | None = None,
    top_n: int = 20,
) -> pd.DataFrame:
    """高风险客户名单：按逾期金额排序并生成原因标签。

    风险分 = 逾期金额 + 0.15 × 在贷余额（近似预期损失暴露）。
    """
    if customers.empty:
        return customers.copy()

    data = customers.copy()
    data["risk_score"] = data["overdue_amount"] + 0.15 * data["balance"]
    high_risk_industries = high_risk_industries or []

    reasons = []
    for row in data.itertuples(index=False):
        tags: list[str] = []
        if row.max_overdue_days >= 90:
            tags.append("M3+ 长期逾期")
        elif row.max_overdue_days >= 60:
            tags.append("M2 逾期")
        elif row.max_overdue_days >= 30:
            tags.append("M1 逾期")
        if row.customer_type == "新客":
            tags.append("新客首贷")
        if row.credit_rating == "D":
            tags.append("D 级客户")
        if row.industry in high_risk_industries:
            tags.append("行业风险溢价")
        reasons.append("、".join(tags) if tags else "综合风险暴露")

    data["reason"] = reasons
    data = data.sort_values("risk_score", ascending=False).head(top_n).reset_index(drop=True)
    data["rank"] = np.arange(1, len(data) + 1)
    return data
