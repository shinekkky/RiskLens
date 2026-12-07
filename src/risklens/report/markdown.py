"""Markdown 报告渲染：把证据化结论组织成可交付的风险分析报告。

报告明确区分：
- 已验证的数据事实
- 基于数据的可能原因
- 需要进一步核实的业务假设
- 建议采取的动作
"""
from __future__ import annotations

from typing import Any, Optional

from ..utils import (
    format_metric_delta,
    format_metric_value,
    md_table,
    money,
    number,
    pct,
    pp,
)

STATUS_LABELS = {
    "completed": "已完成",
    "partial": "部分完成",
    "failed": "失败",
    "running": "执行中",
}

VALIDATION_LABELS = {
    "verified": "通过",
    "partial": "部分通过",
    "failed": "未通过",
}

STEP_TYPE_LABELS = {
    "planning": "规划",
    "tool": "工具",
    "validation": "验证",
    "recovery": "恢复",
    "report": "报告",
}

DIM_LABELS = {
    "industry": "行业",
    "customer_type": "客户类型",
    "customer_cohort": "新老客",
}


def _findings_block(items: list[dict], empty: str = "_无_") -> str:
    if not items:
        return empty
    lines: list[str] = []
    for index, item in enumerate(items, 1):
        evidence = ""
        if item.get("evidence_ids"):
            evidence = f"（证据 {'、'.join(item['evidence_ids'])}）"
        lines.append(f"{index}. {item['text']}{evidence}")
    return "\n".join(lines)


def _metric_table(metric: dict) -> str:
    return md_table(
        ["指标 ID", "指标名称", "业务类别", "口径说明", "计算公式", "来源", "单位", "方向"],
        [
            [
                metric.get("metric_id", "-"),
                metric.get("metric_name", "-"),
                metric.get("category", "-"),
                metric.get("description", "-"),
                f"`{metric.get('formula', '-')}`",
                "、".join(metric.get("source_tables", [])),
                metric.get("unit") or "-",
                metric.get("direction_label", metric.get("direction", "-")),
            ]
        ],
    )


def _caveats_block(metric: dict) -> str:
    caveats = metric.get("caveats") or []
    if not caveats:
        return "_无特别口径限制_"
    return "\n".join(f"- {item}" for item in caveats)


def _trend_table(records: list[dict], metric: dict) -> str:
    if not records:
        return "_无趋势数据_"
    rows = []
    prev = None
    for row in sorted(records, key=lambda item: item.get("period", "")):
        raw = row.get("value")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            rows.append([str(row["period"]), "-", ""])
            prev = None
            continue
        mom = "" if prev is None else format_metric_delta(metric, value - prev)
        rows.append([str(row["period"]), format_metric_value(metric, value), mom])
        prev = value
    return md_table(["周期", "指标值", "环比"], rows)


def _anomaly_table(anomaly: Optional[dict], metric: dict) -> str:
    if not anomaly:
        return "_未执行异常诊断_"
    items = anomaly.get("anomalies") or []
    if not items:
        return f"_窗口内未识别到超过稳健 Z 阈值 {anomaly.get('threshold', 2.2):.1f} 的异常点_"
    rows = [
        [
            item["period"],
            format_metric_value(metric, item["value"]),
            f"{item['robust_z']:+.2f}",
            item["direction"],
        ]
        for item in items
    ]
    return md_table(["异常时点", "指标值", "稳健 Z", "方向"], rows)


def _change_point_table(trend: Optional[dict], metric: dict) -> str:
    if not trend:
        return ""
    points = trend.get("change_points") or []
    if not points:
        return "_未检测到显著变点_"
    rows = [
        [
            point["period"],
            format_metric_value(metric, point["value"]),
            format_metric_value(metric, point["baseline"]),
            format_metric_delta(metric, point["change"]),
            f"{point['z_score']:+.2f}",
        ]
        for point in points
    ]
    return md_table(["时点", "指标值", "滚动基线", "变化", "稳健 Z"], rows)


def _attribution_table(result: Optional[dict], dim: str, metric: dict) -> str:
    if not result:
        return ""
    payload = (result.get("dimensions") or {}).get(dim)
    if not payload or not payload.get("records"):
        return ""
    group_col = payload.get("group_col", dim)
    rows = []
    for row in payload["records"]:
        rows.append(
            [
                str(row.get(group_col)),
                format_metric_value(metric, row.get("base_rate")),
                format_metric_value(metric, row.get("current_rate")),
                format_metric_delta(metric, row.get("delta_rate")),
                pp(row.get("risk_effect")),
                pp(row.get("mix_effect")),
                pp(row.get("interaction")),
                f"{float(row.get('contribution_share', 0.0)):.1%}",
            ]
        )
    return md_table(
        [
            DIM_LABELS.get(dim, group_col),
            "基期",
            "当期",
            "变化",
            "风险效应",
            "结构效应",
            "交互效应",
            "贡献占比",
        ],
        rows,
    )


def _customer_table(result: Optional[dict]) -> str:
    if not result or not result.get("records"):
        return "_无客户名单_"
    rows = []
    for row in result["records"]:
        rows.append(
            [
                str(row.get("rank", "")),
                str(row.get("customer_id", "")),
                str(row.get("industry", "")),
                str(row.get("region", "")),
                str(row.get("customer_type", "")),
                str(row.get("credit_rating", "")),
                money(row.get("overdue_amount")),
                money(row.get("balance")),
                str(int(row.get("max_overdue_days", 0))),
                str(row.get("reason", "")),
            ]
        )
    return md_table(
        [
            "排名",
            "客户 ID",
            "行业",
            "地区",
            "客户类型",
            "评级",
            "逾期金额",
            "在贷余额",
            "最大逾期天数",
            "风险标签",
        ],
        rows,
    )


def _concentration_block(result: Optional[dict]) -> str:
    if not result:
        return "_未执行集中度分析_"
    top3 = result.get("top3") or []
    table = md_table(
        ["行业", "放款份额"],
        [[item["dimension"], pct(item["share"], 1)] for item in top3],
    )
    shifts = result.get("share_shift") or []
    shift_table = ""
    if shifts:
        shift_table = "\n\n**份额迁移（前 5）**\n\n" + md_table(
            ["行业", "基期份额", "当期份额", "变化"],
            [
                [
                    item["dimension"],
                    pct(item.get("base_share"), 1),
                    pct(item.get("current_share"), 1),
                    pp(item.get("delta_share")),
                ]
                for item in sorted(
                    shifts, key=lambda item: abs(item.get("delta_share", 0.0)), reverse=True
                )[:5]
            ],
        )
    return (
        f"- 当期 HHI：**{result['hhi']:.0f}**（{result['level']}）\n"
        f"- HHI 变化：**{result['delta_hhi']:+.0f}** 点\n"
        f"- 前三大行业 CR3：**{pct(result.get('cr3', 0.0), 1)}**\n\n"
        f"{table}{shift_table}"
    )


def _query_block(result: Optional[dict], metric: dict) -> str:
    if not result:
        return "_未执行指标查询_"
    if metric.get("metric_id") == "expected_loss":
        return md_table(
            ["项目", "数值"],
            [
                ["预期损失 EL", money(result.get("expected_loss"))],
                ["预期损失率", pct(result.get("expected_loss_rate"))],
                ["PD", pct(result.get("pd"))],
                ["LGD", pct(result.get("lgd"))],
                ["EAD", money(result.get("ead"))],
                ["历史回收率", pct(result.get("recovery_rate"))],
                ["LGD 来源", str(result.get("lgd_source", "-"))],
            ],
        )
    records = result.get("records") or []
    if not records:
        if "value" in result:
            return f"当期值：**{format_metric_value(metric, result['value'])}**"
        return "_无查询结果_"
    if len(records) == 1 and "value" in records[0]:
        return f"当期值：**{format_metric_value(metric, records[0]['value'])}**"
    columns = list(records[0].keys())
    rows = []
    for row in records[:20]:
        rows.append(
            [
                format_metric_value(metric, row[column]) if column == "value" else str(row[column])
                for column in columns
            ]
        )
    return md_table([str(column) for column in columns], rows)


def _validation_block(validation: Optional[dict]) -> str:
    if not validation:
        return "_未执行证据校验_"
    status = VALIDATION_LABELS.get(validation.get("status"), validation.get("status", "-"))
    checks = md_table(
        ["检查项", "结果", "说明"],
        [
            [check["name"], "通过" if check["passed"] else "未通过", check["detail"]]
            for check in validation.get("checks", [])
        ],
    )
    issues = validation.get("issues") or []
    issue_block = ""
    if issues:
        issue_block = "\n\n**问题明细**\n\n" + "\n".join(f"- {item}" for item in issues)
    return (
        f"- 校验状态：**{status}**\n"
        f"- 证据覆盖率：**{validation.get('evidence_coverage', 0.0):.1%}**\n"
        f"- 无法复算 claim：**{validation.get('unsupported_claims', 0)} / "
        f"{validation.get('total_claims', 0)}**\n\n"
        f"{checks}{issue_block}"
    )


def _error_block(errors: list[dict], retries: list[dict]) -> str:
    parts: list[str] = []
    if errors:
        parts.append(
            md_table(
                ["工具", "错误类型", "信息"],
                [
                    [item.get("tool", ""), item.get("error_type", ""), item.get("message", "")]
                    for item in errors
                ],
            )
        )
    if retries:
        parts.append(
            "**恢复记录**\n\n"
            + md_table(
                ["工具", "尝试", "错误类型", "动作", "原因"],
                [
                    [
                        item.get("tool", ""),
                        str(item.get("attempt", "")),
                        item.get("error_type", ""),
                        item.get("action", ""),
                        item.get("reason", ""),
                    ]
                    for item in retries
                ],
            )
        )
    return "\n\n".join(parts) if parts else "_本次执行未发生错误或重试_"


def _trace_table(trace: list[dict]) -> str:
    if not trace:
        return "_无执行轨迹_"
    rows = [
        [
            str(index),
            STEP_TYPE_LABELS.get(item.get("step_type", ""), item.get("step_type", "")),
            item.get("tool_name") or "-",
            item.get("status", ""),
            f"{float(item.get('latency_ms', 0)):.1f}ms",
            item.get("output_summary", ""),
        ]
        for index, item in enumerate(trace, 1)
    ]
    return md_table(["#", "类型", "工具", "状态", "耗时", "输出摘要"], rows)


def _evidence_table(evidence: list[dict]) -> str:
    if not evidence:
        return "_无证据_"
    rows = []
    for item in evidence:
        sql = (item.get("sql") or "").replace("\n", " ")
        if len(sql) > 90:
            sql = sql[:87] + "..."
        params = ", ".join(str(param) for param in item.get("params", []))
        values = item.get("values") or {}
        summary = "、".join(f"{key}={values[key]}" for key in list(values)[:3])
        rows.append(
            [
                item.get("evidence_id", ""),
                item.get("tool_name", ""),
                item.get("metric_id", "") or "-",
                f"`{sql}`" if sql else "-",
                params or "-",
                summary or "-",
            ]
        )
    return md_table(["证据 ID", "工具", "指标", "SQL", "参数", "关键值"], rows)


def render_risk_report(bundle: dict[str, Any]) -> str:
    metric = bundle.get("metric") or {}
    window = bundle.get("window") or {}
    findings = bundle.get("findings") or []
    results = bundle.get("results") or {}
    charts = bundle.get("charts") or {}
    plan = bundle.get("plan") or {}
    validation = bundle.get("validation")

    facts = [item for item in findings if item.get("kind") == "verified_fact"]
    causes = [item for item in findings if item.get("kind") == "possible_cause"]
    hypotheses = [item for item in findings if item.get("kind") == "hypothesis"]
    actions = [item for item in findings if item.get("kind") == "action"]

    status = STATUS_LABELS.get(bundle.get("status", ""), bundle.get("status", "-"))
    generated_at = bundle.get("generated_at", "")
    # 只有通过证据校验，数字才能进入「已验证」区；否则明确标注为未经验证
    validation_status = str(
        bundle.get("validation_status")
        or (validation or {}).get("status", "")
        or ""
    )
    verified = validation_status == "verified"
    facts_title = "已验证的数据事实" if verified else "未经验证的数据事实"
    facts_warning = ""
    if not verified and facts:
        facts_warning = (
            f"> **证据校验未通过（{validation_status or '未执行'}）**："
            "以下数字仅作诊断参考，不得作为已验证结论。\n\n"
        )

    # ---------------- 趋势与异常 ----------------
    trend = results.get("analyze_trend")
    anomaly = results.get("detect_anomaly")
    trend_parts: list[str] = []
    if trend:
        trend_parts.append(_trend_table(trend.get("records") or [], metric))
        if charts.get("trend"):
            trend_parts.append(f"![指标趋势]({charts['trend']})")
        change_table = _change_point_table(trend, metric)
        if change_table:
            trend_parts.append("**变点检测**\n\n" + change_table)
    else:
        trend_parts.append("_本次任务未执行趋势分析_")

    anomaly_parts = [_anomaly_table(anomaly, metric)]
    if anomaly and anomaly.get("out_of_control_count"):
        anomaly_parts.append(
            f"EWMA 控制图标记 {anomaly['out_of_control_count']} 个失控时点。"
        )

    # ---------------- 归因 ----------------
    attribution = results.get("attribute_risk_change")
    attribution_parts: list[str] = []
    if attribution:
        attribution_parts.append(
            "> 总指标变化 Δr = Σ(风险效应) + Σ(结构效应) + Σ(交互效应)；\n"
            "> 风险效应代表客群内部风险恶化，结构效应代表高风险客群占比上升。"
        )
        for dim in ("industry", "customer_type", "customer_cohort"):
            table = _attribution_table(attribution, dim, metric)
            if table:
                attribution_parts.append(f"### {DIM_LABELS[dim]}\n\n{table}")
        if charts.get("industry"):
            attribution_parts.append(f"![行业贡献]({charts['industry']})")
        if charts.get("customer"):
            attribution_parts.append(f"![客户类型对比]({charts['customer']})")
    else:
        attribution_parts.append("_本次任务未执行比率归因_")

    # ---------------- 集中度 ----------------
    concentration = results.get("get_concentration")
    concentration_md = _concentration_block(concentration)
    if concentration and charts.get("concentration"):
        concentration_md += f"\n\n![行业放款份额]({charts['concentration']})"

    # ---------------- 客户 ----------------
    customers = results.get("rank_risky_customers")
    customer_md = _customer_table(customers)
    if customers and charts.get("customers"):
        customer_md += f"\n\n![高风险客户]({charts['customers']})"

    # ---------------- 指标查询 ----------------
    query_md = _query_block(results.get("query_metric"), metric)

    # ---------------- SQL 附录 ----------------
    sql_evidence = [item for item in bundle.get("evidence", []) if item.get("sql")]
    primary_sql = ""
    if sql_evidence:
        primary_sql = sql_evidence[0]["sql"]
        params = sql_evidence[0].get("params") or []
    else:
        params = []
    sql_block = f"```sql\n{primary_sql}\n```" if primary_sql else "_本次任务未执行 SQL_"
    if params:
        sql_block += "\n\n**绑定参数**：`" + ", ".join(str(p) for p in params) + "`"

    # ---------------- 组装 ----------------
    numerals = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二", "十三", "十四", "十五"]
    sections: list[tuple[str, str]] = [
        (facts_title, facts_warning + _findings_block(facts, "_暂无可验证的数据事实_")),
        ("基于数据的可能原因", _findings_block(causes, "_本次分析没有形成可支持的归因结论_")),
        ("需要进一步核实的业务假设", _findings_block(hypotheses, "_无_")),
        ("建议采取的动作", _findings_block(actions, "_无_")),
        (
            "指标口径与分析范围",
            f"{_metric_table(metric)}\n\n"
            f"**口径限制**\n\n{_caveats_block(metric)}\n\n"
            f"- 任务类型：{plan.get('task_type', '-')} ｜ 规划器：{bundle.get('planner', '-')}\n"
            f"- 当期：{window.get('current_start', '-')} ~ {window.get('current_end', '-')}\n"
            f"- 基期：{window.get('base_start', '-')} ~ {window.get('base_end', '-')}\n"
            f"- 趋势窗口：{window.get('trend_start', '-')} ~ {window.get('trend_end', '-')}\n"
            "- 数据说明：合成数据，异常为主动注入，仅用于方法演示。",
        ),
        ("核心指标结果", query_md),
        ("趋势与变点", "\n\n".join(trend_parts)),
        ("异常诊断", "\n\n".join(anomaly_parts)),
        ("风险归因", "\n\n".join(attribution_parts)),
        ("行业集中度", concentration_md),
        ("高风险客户清单", customer_md),
        ("证据验证", _validation_block(validation)),
        ("执行异常与恢复", _error_block(bundle.get("errors") or [], bundle.get("retries") or [])),
        ("分析链路", _trace_table(bundle.get("trace") or [])),
        ("附录：证据清单与 SQL", f"### 证据清单\n\n{_evidence_table(bundle.get('evidence') or [])}\n\n### 主查询 SQL\n\n{sql_block}"),
    ]

    body = "\n\n".join(
        f"## {numerals[index]}、{title}\n\n{content}"
        for index, (title, content) in enumerate(sections)
    )
    files = ""
    if bundle.get("report_path"):
        files = f"\n> 报告文件：{bundle['report_path']}"

    return f"""# 风险分析报告：{bundle.get('question', '')}

> 任务 {bundle.get('task_id', '-')} ｜ 状态：{status} ｜ 规划器：{bundle.get('planner', '-')} ｜ 生成时间：{generated_at}
> 数据窗口：{window.get('current_start', '-')} ~ {window.get('current_end', '-')} ｜ 核心指标：{metric.get('metric_name', '-')}{files}

{body}
"""
