"""业务洞察与优化建议：把统计结论翻译成可执行的业务动作。"""
from __future__ import annotations

import pandas as pd

from ..utils import money, pct, pp


def _top_positive(decomp: pd.DataFrame, name_col: str) -> dict | None:
    if decomp is None or decomp.empty:
        return None
    positive = decomp[decomp["contribution"] > 0]
    if positive.empty:
        return None
    row = positive.sort_values("contribution", ascending=False).iloc[0]
    return {
        "name": str(row[name_col]),
        "contribution": float(row["contribution"]),
        "contribution_share": float(row.get("contribution_share", 0.0)),
        "risk_effect": float(row.get("risk_effect", 0.0)),
        "mix_effect": float(row.get("mix_effect", 0.0)),
        "current_rate": float(row.get("current_rate", 0.0)),
        "base_rate": float(row.get("base_rate", 0.0)),
    }


def build_insights(
    overall_delta: float,
    industry_decomp: pd.DataFrame | None = None,
    customer_decomp: pd.DataFrame | None = None,
    new_vs_existing: pd.DataFrame | None = None,
    concentration: dict | None = None,
    top_customers: pd.DataFrame | None = None,
    anomalies: list[dict] | None = None,
    metric_name: str = "逾期率",
) -> list[str]:
    """基于归因结果输出 4~6 条业务建议，按优先级排序。"""
    insights: list[str] = []
    industry = _top_positive(industry_decomp, "industry") if industry_decomp is not None else None
    customer = _top_positive(customer_decomp, "customer_type") if customer_decomp is not None else None

    if overall_delta > 0 and industry:
        insights.append(
            f"**行业准入收紧**：对「{industry['name']}」行业新客实施差异化准入——"
            f"初始额度下调 20%~30%、提高收入与多头借贷核验，并设置行业敞口上限。"
            f"该行业贡献了 {industry['contribution_share']:.1%} 的{metric_name}增幅"
            f"（风险效应 {pp(industry['risk_effect'])}、结构效应 {pp(industry['mix_effect'])}）。"
        )

    if overall_delta > 0 and new_vs_existing is not None and not new_vs_existing.empty:
        new_row = new_vs_existing[new_vs_existing["customer_type"] == "新增客户"]
        old_row = new_vs_existing[new_vs_existing["customer_type"] == "存量客户"]
        new_share = float(new_row["contribution_share"].iloc[0]) if not new_row.empty else 0.0
        old_share = float(old_row["contribution_share"].iloc[0]) if not old_row.empty else 0.0
        new_risk = float(new_row["risk_effect"].iloc[0]) if not new_row.empty else 0.0
        new_mix = float(new_row["mix_effect"].iloc[0]) if not new_row.empty else 0.0
        if new_share >= old_share:
            if new_risk >= abs(new_mix):
                insights.append(
                    f"**新增客群风险恶化**：新增客户贡献 {new_share:.1%} 的{metric_name}上升，"
                    f"且以客群内部风险效应为主（{pp(new_risk)}），并非单纯的业务规模扩张"
                    f"（结构效应 {pp(new_mix)}）。建议在获客端增加反欺诈与还款能力校验，"
                    "首贷额度与期限同步收敛，并对已放款新客做早期预警。"
                )
            else:
                insights.append(
                    f"**获客结构优化**：新增客户贡献 {new_share:.1%} 的{metric_name}上升，"
                    f"主要由业务规模扩张带来的结构效应驱动（{pp(new_mix)}）。"
                    "建议控制高风险客群放款增速，优化获客渠道结构。"
                )
        else:
            insights.append(
                f"**存量风险处置**：存量客户贡献 {old_share:.1%} 的{metric_name}上升，"
                "说明老客户风险正在恶化。建议对 M1/M2 客户启动分级催收，"
                "M2 以上转专项处置，并复盘额度调整策略。"
            )

    if customer and overall_delta > 0:
        insights.append(
            f"**客群分层管理**：「{customer['name']}」{metric_name}由 {pct(customer['base_rate'])} "
            f"升至 {pct(customer['current_rate'])}，是风险恶化最明显的客群；"
            "建议单独设置准入评分卡与额度策略，避免“一刀切”误伤优质客户。"
        )

    if top_customers is not None and not top_customers.empty:
        total_overdue = float(top_customers["overdue_amount"].sum())
        m3_count = int((top_customers["max_overdue_days"] >= 90).sum())
        insights.append(
            f"**优先处置名单**：高风险客户 TOP{len(top_customers)} 合计逾期金额 "
            f"{money(total_overdue)}，其中 M3+ 长期逾期 {m3_count} 户；"
            "建议按“金额 × 回收概率”排序，优先电催与法诉，并同步冻结新增授信。"
        )

    if concentration is not None:
        delta = float(concentration.get("delta_hhi", 0.0))
        if abs(delta) >= 20:
            direction = "上升" if delta > 0 else "下降"
            insights.append(
                f"**集中度限额**：行业 HHI {direction} {abs(delta):.0f} 点至 "
                f"{concentration['hhi']:.0f}（{concentration['level']}），"
                f"前三大行业占比 {pct(concentration.get('cr3', 0.0), 1)}；"
                "建议设置单一行业敞口上限，避免风险过度集中。"
            )

    if anomalies:
        latest = anomalies[0]
        insights.append(
            f"**异常监控闭环**：{latest['period']} 指标出现{latest['direction']}异常"
            f"（稳健 Z={latest['robust_z']:+.2f}），建议将该时点纳入复盘，"
            "并建立周度阈值预警（M1+、M3+、核销率、HHI 四类指标）。"
        )
    else:
        insights.append(
            "**常态化监控**：建立周度指标看板（M1+、M3+ 不良率、核销率、行业 HHI），"
            "设置同比/环比双阈值告警，并沉淀指标口径文档，避免口径漂移。"
        )

    return insights[:6]
