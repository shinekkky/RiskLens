"""损失表现分析：预期损失 EL = PD × LGD × EAD。"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ..db import query_df
from ..utils import shift_month

DEFAULT_LGD = 0.55
MIN_LGD = 0.20
MAX_LGD = 0.95


def _filters(filters: dict | None, alias: str = "c") -> tuple[list[str], list]:
    clauses: list[str] = []
    params: list = []
    for column, value in (filters or {}).items():
        clauses.append(f"{alias}.{column} = ?")
        params.append(value)
    return clauses, params


def compute_expected_loss(
    db_path: Path | str,
    end: str,
    filters: dict | None = None,
    lgd_assumption: float = DEFAULT_LGD,
    lookback_months: int = 12,
) -> dict:
    """组合级预期损失估算。

    口径
    ----
    - PD：评级维度 12 个月滚动违约率（进入 M3+ 视为违约），按期末 EAD 加权。
    - LGD：1 - 历史回收率（回收金额 / 核销金额），历史不足时使用缺省假设。
    - EAD：期末在贷余额。
    """
    lookback_start = shift_month(end, -(lookback_months - 1))
    filter_sql, filter_params = _filters(filters)

    ead_where = ["s.snapshot_month = ?", *filter_sql]
    ead_params = [end, *filter_params]

    default_sql = f"""
        WITH loan_default AS (
            SELECT l.loan_id, c.credit_rating,
                   MAX(CASE WHEN s.risk_stage IN ('M3', 'M3+') THEN 1 ELSE 0 END) AS defaulted
            FROM fact_loan l
            JOIN dim_customer c ON c.customer_id = l.customer_id
            JOIN fact_risk_snapshot s ON s.loan_id = l.loan_id
            WHERE s.snapshot_month BETWEEN ? AND ?
            GROUP BY l.loan_id, c.credit_rating
        ),
        pd_rating AS (
            SELECT credit_rating, AVG(defaulted) * 1.0 AS pd
            FROM loan_default
            GROUP BY credit_rating
        ),
        ead AS (
            SELECT c.credit_rating, SUM(s.balance) AS ead
            FROM fact_risk_snapshot s
            JOIN fact_loan l ON l.loan_id = s.loan_id
            JOIN dim_customer c ON c.customer_id = l.customer_id
            WHERE {' AND '.join(ead_where)}
            GROUP BY c.credit_rating
        )
        SELECT e.credit_rating, COALESCE(p.pd, 0.0) AS pd, e.ead
        FROM ead e
        LEFT JOIN pd_rating p ON p.credit_rating = e.credit_rating
        ORDER BY e.credit_rating
    """
    detail = query_df(db_path, default_sql, [lookback_start, end, *ead_params])
    detail["pd"] = detail["pd"].astype(float)
    detail["ead"] = detail["ead"].astype(float)
    total_ead = float(detail["ead"].sum())
    portfolio_pd = (
        float((detail["pd"] * detail["ead"]).sum() / total_ead) if total_ead > 0 else 0.0
    )

    loss_filter_sql, loss_filter_params = _filters(filters)
    loss_sql = f"""
        SELECT
            COALESCE(SUM(CASE WHEN e.event_type = '回收' THEN e.amount ELSE 0 END), 0) AS recovery,
            COALESCE(SUM(CASE WHEN e.event_type = '核销' THEN e.amount ELSE 0 END), 0) AS write_off
        FROM fact_loss_event e
        JOIN fact_loan l ON l.loan_id = e.loan_id
        JOIN dim_customer c ON c.customer_id = l.customer_id
        WHERE e.event_month BETWEEN ? AND ?
        {'AND ' + ' AND '.join(loss_filter_sql) if loss_filter_sql else ''}
    """
    loss = query_df(db_path, loss_sql, [lookback_start, end, *loss_filter_params])
    recovery = float(loss.iloc[0]["recovery"]) if not loss.empty else 0.0
    write_off = float(loss.iloc[0]["write_off"]) if not loss.empty else 0.0
    observed_recovery_rate = recovery / write_off if write_off > 0 else None
    if observed_recovery_rate is None:
        lgd = float(lgd_assumption)
        lgd_source = "缺省假设（历史回收数据不足）"
    else:
        lgd = min(MAX_LGD, max(MIN_LGD, 1.0 - observed_recovery_rate))
        lgd_source = "1 - 历史回收率"

    expected_loss = portfolio_pd * lgd * total_ead
    return {
        "expected_loss": expected_loss,
        "expected_loss_rate": expected_loss / total_ead if total_ead > 0 else 0.0,
        "pd": portfolio_pd,
        "lgd": lgd,
        "lgd_source": lgd_source,
        "ead": total_ead,
        "recovery_rate": observed_recovery_rate or 0.0,
        "write_off_amount": write_off,
        "recovery_amount": recovery,
        "lookback_start": lookback_start,
        "lookback_end": end,
        "rating_detail": detail.to_dict("records"),
        "methodology": {
            "pd": "评级维度 12 个月滚动违约率（进入 M3+ 视为违约），按期末 EAD 加权",
            "lgd": "1 - 历史回收率（回收/核销）；历史不足时使用 55% 缺省假设",
            "ead": "期末在贷余额（剩余本金）",
        },
    }


def aggregate_expected_loss(records: Iterable[dict]) -> dict:
    """把多个分组的 EL 结果汇总。"""
    total_el = sum(float(item.get("expected_loss", 0.0)) for item in records)
    total_ead = sum(float(item.get("ead", 0.0)) for item in records)
    return {
        "expected_loss": total_el,
        "ead": total_ead,
        "expected_loss_rate": total_el / total_ead if total_ead > 0 else 0.0,
    }
