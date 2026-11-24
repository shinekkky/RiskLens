"""把工具结果翻译成结构化结论。

四种结论严格分开：
- verified_fact：可由证据复算的数据事实；
- possible_cause：基于归因分解的可能原因（有数据支持，但不等于因果）；
- hypothesis：需要进一步核实的业务假设（当前数据无法证明）；
- action：建议动作。
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from ..analysis.insights import build_insights
from ..semantic.catalog import DIM_LABELS, Metric, get_metric
from ..utils import format_metric_delta, format_metric_value, money, number, pct, pp
from .state import (
    FINDING_ACTION,
    FINDING_CAUSE,
    FINDING_FACT,
    FINDING_HYPOTHESIS,
    AgentState,
    Finding,
)


def _claim(label: str, value, evidence_id: str, path: str, unit: str = "") -> dict:
    return {
        "label": label,
        "value": value,
        "unit": unit,
        "evidence_id": evidence_id,
        "path": path,
    }


def _ev(result) -> Optional[str]:
    return result.evidence_ids[0] if result and result.evidence_ids else None


def _fmt(metric: Metric, value) -> str:
    return format_metric_value(metric.to_dict(), value)


def _fmt_delta(metric: Metric, value) -> str:
    return format_metric_delta(metric.to_dict(), value)


def _dim_label(dim: str) -> str:
    if dim == "customer_cohort":
        return "新老客"
    return DIM_LABELS.get(dim, dim)


def _add(
    state: AgentState,
    text: str,
    kind: str,
    claims: list[dict] | None = None,
    evidence_id: Optional[str] = None,
    evidence_ids: list[str] | None = None,
) -> None:
    ids = list(evidence_ids or [])
    if evidence_id:
        ids.append(evidence_id)
    state.add_finding(
        Finding(
            text=text,
            kind=kind,
            evidence_ids=list(dict.fromkeys(ids)),
            claims=[c for c in (claims or []) if c.get("value") is not None],
        )
    )


def build_findings(state: AgentState) -> None:
    metric = get_metric(state.plan.metric_id)
    window = state.windows

    query = state.result("query_metric")
    trend = state.result("analyze_trend")
    anomaly = state.result("detect_anomaly")
    attribution = state.result("attribute_risk_change")
    customers = state.result("rank_risky_customers")
    concentration = state.result("get_concentration")

    # ---------------- 指标查询 ----------------
    if query and query.success:
        ev = _ev(query)
        data = query.data
        mode = data.get("mode", "scalar")
        if "value" in data:
            text = (
                f"{window['current_start']} ~ {window['current_end']}，"
                f"{metric.metric_name}为 {_fmt(metric, data['value'])}。"
            )
            _add(state, text, FINDING_FACT,
                 [_claim(metric.metric_name, data["value"], ev, "value", metric.unit)], ev)
            if metric.metric_id == "expected_loss":
                pd_value = data.get("pd")
                lgd_value = data.get("lgd")
                ead_value = data.get("ead")
                text = (
                    f"预期损失按 PD {pct(pd_value)} × LGD {pct(lgd_value)} × "
                    f"EAD {money(ead_value)} 估算；其中 PD 为评级维度 12 个月滚动违约率"
                    f"（按 EAD 加权），LGD = 1 - 历史回收率。"
                )
                _add(
                    state, text, FINDING_FACT,
                    [
                        _claim("PD", pd_value, ev, "pd", "%"),
                        _claim("LGD", lgd_value, ev, "lgd", "%"),
                        _claim("EAD", ead_value, ev, "ead", "元"),
                    ],
                    ev,
                )
        elif mode == "group" and data.get("top"):
            top = data["top"]
            dim_col = next((key for key in top if key != "value"), "dimension")
            _add(
                state,
                f"按{_dim_label(dim_col)}看，「{top.get(dim_col)}」的{metric.metric_name}"
                f"最高，为 {_fmt(metric, top.get('value'))}。",
                FINDING_FACT,
                [
                    _claim("排名第一分组", top.get(dim_col), ev, "top_dimension_value"),
                    _claim(metric.metric_name, top.get("value"), ev, "top_value", metric.unit),
                ],
                ev,
            )

    # ---------------- 趋势 ----------------
    if trend and trend.success:
        ev = _ev(trend)
        summary = trend.data["summary"]
        text = (
            f"近 {len(trend.data['records'])} 个月，{metric.metric_name}由 "
            f"{_fmt(metric, summary['first'])} 变化至 {_fmt(metric, summary['latest'])}"
            f"（{_fmt_delta(metric, summary['change'])}），整体呈{summary['direction']}趋势；"
            f"峰值出现在 {summary['max_period']}（{_fmt(metric, summary['max_value'])}）。"
        )
        _add(
            state, text, FINDING_FACT,
            [
                _claim("期初值", summary["first"], ev, "first", metric.unit),
                _claim("期末值", summary["latest"], ev, "latest", metric.unit),
                _claim("变化幅度", summary["change"], ev, "change", metric.unit),
            ],
            ev,
        )
        change_points = trend.data.get("change_points") or []
        if change_points:
            point = max(change_points, key=lambda item: abs(item["z_score"]))
            index = trend.data["change_points"].index(point)
            _add(
                state,
                f"变点检测显示，{point['period']} 相对前 3 个月基线出现"
                f"{point['direction']}（稳健 Z={point['z_score']:+.2f}），"
                f"指标值为 {_fmt(metric, point['value'])}。",
                FINDING_FACT,
                [
                    _claim("变点时点", point["period"], ev, f"change_points.{index}.period"),
                    _claim("变点指标值", point["value"], ev, f"change_points.{index}.value", metric.unit),
                    _claim("变点稳健Z", point["z_score"], ev, f"change_points.{index}.z_score"),
                ],
                ev,
            )

    # ---------------- 异常 ----------------
    if anomaly and anomaly.success:
        ev = _ev(anomaly)
        anomalies = anomaly.data.get("anomalies") or []
        if anomalies:
            top = anomalies[0]
            _add(
                state,
                f"{top['period']} 的{metric.metric_name}出现{top['direction']}异常"
                f"（稳健 Z={top['robust_z']:+.2f}，阈值 {anomaly.data['threshold']:.1f}），"
                f"为窗口内偏离最大的时点。",
                FINDING_FACT,
                [
                    _claim("异常时点", top["period"], ev, "top_period"),
                    _claim("异常指标值", top["value"], ev, "top_value", metric.unit),
                    _claim("稳健Z", top["robust_z"], ev, "top_z"),
                ],
                ev,
            )
        else:
            _add(
                state,
                f"窗口内未识别到超过稳健 Z 阈值 {anomaly.data['threshold']:.1f} 的异常点。",
                FINDING_FACT,
                [_claim("异常点数量", 0, ev, "anomaly_count")],
                ev,
            )

    # ---------------- 归因 ----------------
    if attribution and attribution.success:
        ev = _ev(attribution)
        dims = attribution.data.get("dimensions") or {}
        industry = dims.get("industry")
        if industry and industry.get("top"):
            top = industry["top"]
            _add(
                state,
                f"行业维度上，「{top.get('industry')}」贡献了 "
                f"{float(top.get('contribution_share', 0.0)):.1%} 的{metric.metric_name}变化"
                f"（{pp(top.get('contribution', 0.0))}），其中风险效应 "
                f"{pp(top.get('risk_effect', 0.0))}、结构效应 {pp(top.get('mix_effect', 0.0))}。",
                FINDING_FACT,
                [
                    _claim("贡献最大行业", top.get("industry"), ev, "industry.top_name"),
                    _claim("贡献占比", top.get("contribution_share"), ev, "industry.top_contribution_share"),
                    _claim("贡献绝对值", top.get("contribution"), ev, "industry.top_contribution"),
                    _claim("风险效应", top.get("risk_effect"), ev, "industry.top_risk_effect"),
                    _claim("结构效应", top.get("mix_effect"), ev, "industry.top_mix_effect"),
                ],
                ev,
            )
            risk_effect = float(top.get("risk_effect", 0.0))
            mix_effect = float(top.get("mix_effect", 0.0))
            if abs(risk_effect) >= abs(mix_effect):
                text = (
                    f"该行业的变化主要由客群内部风险恶化驱动（风险效应 {pp(risk_effect)}），"
                    f"而非行业结构迁移（结构效应 {pp(mix_effect)}）。"
                )
            else:
                text = (
                    f"该行业的变化主要由行业结构迁移驱动（结构效应 {pp(mix_effect)}），"
                    f"而非客群内部风险变化（风险效应 {pp(risk_effect)}）。"
                )
            _add(
                state, text, FINDING_CAUSE,
                [
                    _claim("风险效应", risk_effect, ev, "industry.top_risk_effect"),
                    _claim("结构效应", mix_effect, ev, "industry.top_mix_effect"),
                ],
                ev,
            )

        customer = dims.get("customer_type")
        if customer and customer.get("top"):
            top = customer["top"]
            _add(
                state,
                f"客户类型上，「{top.get('customer_type')}」贡献 "
                f"{float(top.get('contribution_share', 0.0)):.1%} 的变化，"
                f"{metric.metric_name}由 {_fmt(metric, top.get('base_rate'))} "
                f"升至 {_fmt(metric, top.get('current_rate'))}。",
                FINDING_FACT,
                [
                    _claim("贡献最大客群", top.get("customer_type"), ev, "customer_type.top_name"),
                    _claim("贡献占比", top.get("contribution_share"), ev, "customer_type.top_contribution_share"),
                    _claim("基期值", top.get("base_rate"), ev, "customer_type.top_base_rate", metric.unit),
                    _claim("当期值", top.get("current_rate"), ev, "customer_type.top_current_rate", metric.unit),
                ],
                ev,
            )

        cohort = dims.get("customer_cohort")
        if cohort:
            rows = {row.get("customer_type"): row for row in cohort.get("records", [])}
            new_row = rows.get("新增客户", {})
            old_row = rows.get("存量客户", {})
            new_share = float(new_row.get("contribution_share", 0.0))
            old_share = float(old_row.get("contribution_share", 0.0))
            new_risk = float(new_row.get("risk_effect", 0.0))
            new_mix = float(new_row.get("mix_effect", 0.0))
            _add(
                state,
                f"从增量来源看，新增客户贡献 {new_share:.1%}、存量客户贡献 {old_share:.1%}；"
                f"新增客户的风险效应为 {pp(new_risk)}、结构效应为 {pp(new_mix)}。",
                FINDING_FACT,
                [
                    _claim("新增客户贡献占比", new_share, ev, "customer_cohort.new_contribution_share"),
                    _claim("存量客户贡献占比", old_share, ev, "customer_cohort.existing_contribution_share"),
                    _claim("新增客户风险效应", new_risk, ev, "customer_cohort.new_risk_effect"),
                    _claim("新增客户结构效应", new_mix, ev, "customer_cohort.new_mix_effect"),
                ],
                ev,
            )
            if new_risk >= abs(new_mix):
                cause = (
                    f"新增客群的变化以内部风险恶化为主（风险效应 {pp(new_risk)}），"
                    f"而不是单纯的业务规模扩张（结构效应 {pp(new_mix)}）。"
                )
            else:
                cause = (
                    f"新增客群的变化主要来自业务规模扩张带来的结构效应（{pp(new_mix)}），"
                    f"而非客群内部风险恶化（风险效应 {pp(new_risk)}）。"
                )
            _add(
                state, cause, FINDING_CAUSE,
                [
                    _claim("新增客户风险效应", new_risk, ev, "customer_cohort.new_risk_effect"),
                    _claim("新增客户结构效应", new_mix, ev, "customer_cohort.new_mix_effect"),
                ],
                ev,
            )
            _add(
                state,
                "该客群风险恶化的具体触发因素（如获客渠道下沉、收入波动、外部景气度变化）"
                "当前数据无法直接验证，需要结合渠道、账龄迁移与外部数据进一步核实。",
                FINDING_HYPOTHESIS,
            )

    # ---------------- 客户名单 ----------------
    if customers and customers.success:
        ev = _ev(customers)
        data = customers.data
        top = data["records"][0] if data.get("records") else {}
        _add(
            state,
            f"高风险客户 TOP{data['top_n']} 合计逾期金额 {money(data['total_overdue'])}，"
            f"其中 M3+ 长期逾期 {data['m3_count']} 户；风险最高客户为 "
            f"{top.get('customer_id')}（{top.get('industry')}，逾期 "
            f"{money(top.get('overdue_amount'))}，最大逾期 {int(top.get('max_overdue_days', 0))} 天）。",
            FINDING_FACT,
            [
                _claim("客户数", data.get("top_n"), ev, "count"),
                _claim("合计逾期金额", data.get("total_overdue"), ev, "total_overdue", "元"),
                _claim("M3+客户数", data.get("m3_count"), ev, "m3_count"),
                _claim("风险最高客户", top.get("customer_id"), ev, "top_customer"),
                _claim("最高客户逾期金额", top.get("overdue_amount"), ev, "top_overdue", "元"),
                _claim("最高客户最大逾期天数", top.get("max_overdue_days"), ev, "top_overdue_days"),
            ],
            ev,
        )
        _add(
            state,
            "名单客户需要人工核查是否存在欺诈、失联或还款能力变化；"
            "当前排序仅基于风险暴露（逾期金额 + 在贷余额），不等于最终损失。",
            FINDING_HYPOTHESIS,
        )

    # ---------------- 集中度 ----------------
    if concentration and concentration.success:
        ev = _ev(concentration)
        data = concentration.data
        _add(
            state,
            f"行业集中度 HHI 为 {data['hhi']:.0f}（{data['level']}），"
            f"较基期 {data['delta_hhi']:+.0f} 点；前三大行业占比（CR3）"
            f"{pct(data['cr3'], 1)}，第一大行业为「{data['top_dimension']}」"
            f"（{pct(data['top_share'], 1)}）。",
            FINDING_FACT,
            [
                _claim("HHI", data["hhi"], ev, "hhi"),
                _claim("HHI变化", data["delta_hhi"], ev, "delta_hhi"),
                _claim("CR3", data["cr3"], ev, "cr3", "%"),
                _claim("第一大行业", data["top_dimension"], ev, "top_dimension"),
                _claim("第一大行业份额", data["top_share"], ev, "top_share", "%"),
            ],
            ev,
        )

    build_recommendations(state)


def _records(result, key: str = "records") -> Optional[pd.DataFrame]:
    if not result or not result.success:
        return None
    records = result.data.get(key)
    if not records:
        return None
    return pd.DataFrame(records)


def build_recommendations(state: AgentState) -> None:
    metric = get_metric(state.plan.metric_id)
    attribution = state.result("attribute_risk_change")
    industry_df = None
    customer_df = None
    cohort_df = None
    overall_delta = 0.0

    if attribution and attribution.success:
        dims = attribution.data.get("dimensions") or {}
        if "industry" in dims:
            industry_df = pd.DataFrame(dims["industry"]["records"])
            overall_delta = float(dims["industry"].get("total_delta", 0.0))
        if "customer_type" in dims:
            customer_df = pd.DataFrame(dims["customer_type"]["records"])
        if "customer_cohort" in dims:
            cohort_df = pd.DataFrame(dims["customer_cohort"]["records"])

    customer_result = state.result("rank_risky_customers")
    top_customers = _records(customer_result)
    concentration = state.result("get_concentration")
    concentration_data = concentration.data if concentration and concentration.success else None
    anomaly = state.result("detect_anomaly")
    anomalies = anomaly.data.get("anomalies") if anomaly and anomaly.success else None

    recommendations = build_insights(
        overall_delta=overall_delta,
        industry_decomp=industry_df,
        customer_decomp=customer_df,
        new_vs_existing=cohort_df,
        concentration=concentration_data,
        top_customers=top_customers if top_customers is not None and not top_customers.empty else None,
        anomalies=anomalies,
        metric_name=metric.metric_name,
    )

    query = state.result("query_metric")
    if query and query.success and metric.metric_id == "expected_loss":
        el = query.data.get("expected_loss")
        if el is not None:
            recommendations.insert(
                0,
                f"**预期损失管理**：组合预期损失约 {money(el)}（EL = PD × LGD × EAD），"
                "建议将 EL 纳入定价、额度与拨备管理，并对 PD 上升的评级客群做准入收紧。",
            )

    state.recommendations = recommendations[:6]
    for text in state.recommendations:
        _add(state, text, FINDING_ACTION)
