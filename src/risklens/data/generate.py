"""合成业务数据生成器。

生成一套可复现的消费金融风控数据，并**刻意注入**一个业务异常：
华东地区、住宿餐饮行业、新客群体在最近数月风险显著恶化，同时该客群
新增放款规模上升。这样后续的异常诊断与归因分析才有真实的业务答案。

所有随机数使用固定 seed，保证结果可复现。
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_END_MONTH, DATA_MONTHS, DB_PATH, RAW_DIR, SCHEMA_SQL, ensure_dirs
from ..utils import month_range, shift_month

INDUSTRIES = ("制造业", "批发零售", "住宿餐饮", "交通运输", "信息技术", "房地产建筑")
INDUSTRY_P = (0.25, 0.22, 0.15, 0.13, 0.10, 0.15)

REGIONS = ("华东", "华南", "华北", "华中", "西部")
REGION_P = (0.40, 0.22, 0.16, 0.12, 0.10)

CHANNELS = ("线上", "线下", "合作渠道")
CHANNEL_P = (0.55, 0.25, 0.20)

RATINGS = ("A", "B", "C", "D")
RATING_P = (0.30, 0.40, 0.22, 0.08)

CUSTOMER_TYPES = ("新客", "老客", "复贷")
PRODUCTS = ("信用贷", "消费分期", "抵押贷")
PRODUCT_P = (0.60, 0.30, 0.10)

ANOMALY_START = "2026-08"   # 华东新客风险开始恶化
VOLUME_BOOST_START = "2026-06"

# 核销损失率假设（用于生成损失事件，与指标口径文档保持一致）
LGD_ASSUMPTION = 0.55


def _month_weights(months: list[str]) -> np.ndarray:
    """基础放款量：逐月增长 + 半年末冲量。"""
    weights = np.linspace(1.0, 1.45, len(months))
    for idx in range(len(months)):
        if idx % 12 in (5, 11):
            weights[idx] *= 1.12
    return weights / weights.sum()


def _customer_table(n_customers: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:06d}" for i in range(1, n_customers + 1)],
            "industry": rng.choice(INDUSTRIES, size=n_customers, p=INDUSTRY_P),
            "region": rng.choice(REGIONS, size=n_customers, p=REGION_P),
            "channel": rng.choice(CHANNELS, size=n_customers, p=CHANNEL_P),
            "credit_rating": rng.choice(RATINGS, size=n_customers, p=RATING_P),
            "register_date": [
                f"{rng.integers(2023, 2025)}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
                for _ in range(n_customers)
            ],
        }
    )


def _expand_loans(customers: pd.DataFrame, n_loans: int, rng: np.random.Generator) -> pd.DataFrame:
    """按客户生成 1~3 笔贷款，得到贷款粒度表。"""
    n_customers = len(customers)
    counts = rng.choice([1, 2, 3], size=n_customers, p=[0.64, 0.26, 0.10])
    while counts.sum() < n_loans:
        counts[rng.integers(0, n_customers)] += 1
    while counts.sum() > n_loans:
        idx = rng.integers(0, n_customers)
        if counts[idx] > 1:
            counts[idx] -= 1

    customer_idx = np.repeat(np.arange(n_customers), counts)
    occurrence = np.concatenate([np.arange(c) for c in counts])

    loan = customers.iloc[customer_idx].reset_index(drop=True)
    loan["occurrence"] = occurrence
    loan["loan_id"] = [f"L{i:07d}" for i in range(1, n_loans + 1)]
    loan["customer_type"] = np.where(
        occurrence == 0, "新客", np.where(occurrence == 1, "老客", "复贷")
    )
    return loan


def _sample_months(loans: pd.DataFrame, months: list[str], rng: np.random.Generator) -> np.ndarray:
    """为每笔贷款抽样放款月份，并对异常客群做规模放大。"""
    base = _month_weights(months)
    result = np.empty(len(loans), dtype=object)
    months_arr = np.array(months)

    # 按客群分组抽样，减少 Python 循环
    groups = loans.groupby(["region", "industry", "customer_type"]).indices
    for (region, industry, ctype), idx in groups.items():
        w = base.copy()
        if region == "华东" and ctype == "新客":
            boost = 2.4 if industry == "住宿餐饮" else (1.5 if industry == "批发零售" else 1.2)
            mask = np.array([m >= VOLUME_BOOST_START for m in months])
            w[mask] *= boost
        elif region == "华南" and industry == "信息技术" and ctype == "新客":
            mask = np.array([m >= "2026-09" for m in months])
            w[mask] *= 1.4
        w = w / w.sum()
        result[idx] = rng.choice(months_arr, size=len(idx), p=w)
    return result


def _risk_probability(loans: pd.DataFrame, month: pd.Series, mob: pd.Series) -> np.ndarray:
    """逐笔贷款逐月违约概率（真实风险生成过程，向量化）。"""
    base = 0.012

    rating_adj = loans["credit_rating"].map(
        {"A": -0.004, "B": 0.0, "C": 0.008, "D": 0.025}
    ).astype(float)
    industry_adj = loans["industry"].map(
        {
            "制造业": -0.003,
            "批发零售": 0.0,
            "住宿餐饮": 0.006,
            "交通运输": 0.002,
            "信息技术": -0.002,
            "房地产建筑": 0.010,
        }
    ).astype(float)
    region_adj = loans["region"].map(
        {"华东": 0.0, "华南": 0.001, "华北": 0.002, "华中": 0.004, "西部": 0.007}
    ).astype(float)
    type_adj = loans["customer_type"].map(
        {"新客": 0.010, "老客": 0.002, "复贷": -0.001}
    ).astype(float)
    mob_adj = 0.006 * np.exp(-mob.to_numpy(dtype=float) / 4.0)

    pd_values = base + rating_adj + industry_adj + region_adj + type_adj + mob_adj

    # ---- 注入异常：华东新客风险恶化 ----
    anomaly_period = (month >= ANOMALY_START).to_numpy()
    east_new = ((loans["region"] == "华东") & (loans["customer_type"] == "新客")).to_numpy()
    industry = loans["industry"].to_numpy()
    mult = np.ones(len(loans))
    mult[anomaly_period & east_new & (industry == "住宿餐饮")] = 4.2
    mult[anomaly_period & east_new & (industry == "批发零售")] = 2.3
    mult[anomaly_period & east_new & ~np.isin(industry, ["住宿餐饮", "批发零售"])] = 1.6

    # 次要信号：华南信息技术新客
    secondary = (
        (month >= "2026-09").to_numpy()
        & ((loans["region"] == "华南") & (loans["industry"] == "信息技术") & (loans["customer_type"] == "新客")).to_numpy()
    )
    mult[secondary] = 1.5

    return np.clip(pd_values.to_numpy() * mult, 0.002, 0.45)


def _snapshot_table(loans: pd.DataFrame, months: list[str], rng: np.random.Generator):
    """生成贷款×月风险快照（向量化）。"""
    month_index = {m: i for i, m in enumerate(months)}
    last_idx = len(months) - 1

    # 1) 构造贷款×活跃月份的长表
    pair_loan = []
    pair_month_idx = []
    pair_mob = []
    for row in loans.itertuples(index=False):
        start_idx = month_index[row.loan_month]
        n_snap = min(row.term_months, last_idx - start_idx + 1)
        if n_snap <= 0:
            continue
        pair_loan.extend([row.loan_id] * n_snap)
        pair_month_idx.extend(range(start_idx, start_idx + n_snap))
        pair_mob.extend(range(n_snap))

    active = pd.DataFrame(
        {"loan_id": pair_loan, "month_idx": pair_month_idx, "mob": pair_mob}
    )
    active = active.merge(loans, on="loan_id", how="left")
    active["snapshot_month"] = active["month_idx"].map(lambda i: months[i])

    # 2) 计算应还 / 余额 / 违约概率
    active["due_amount"] = (
        active["amount"] * (1 + active["rate"] * active["term_months"] / 12) / active["term_months"]
    ).round(2)
    active["balance"] = (
        active["amount"] * (active["term_months"] - active["mob"]) / active["term_months"]
    ).clip(lower=0).round(2)
    active["pd"] = _risk_probability(active, active["snapshot_month"], active["mob"])

    # 3) 违约抽样与逾期天数
    active["delinquent"] = rng.random(len(active)) < active["pd"]
    days = rng.choice([15, 45, 75, 105], size=len(active), p=[0.60, 0.20, 0.12, 0.08])
    active["overdue_days"] = np.where(active["delinquent"], days, 0)
    active["overdue_amount"] = np.where(
        active["delinquent"],
        (active["due_amount"] * rng.uniform(0.30, 1.0, size=len(active))).round(2),
        0.0,
    )

    def _stage(d: int) -> str:
        if d <= 0:
            return "M0"
        if d <= 30:
            return "M1"
        if d <= 60:
            return "M2"
        if d <= 90:
            return "M3"
        return "M3+"

    active["risk_stage"] = active["overdue_days"].map(_stage)

    snapshots = active[
        ["snapshot_month", "loan_id", "due_amount", "overdue_amount", "overdue_days", "risk_stage", "balance"]
    ].copy()

    # 4) 贷款状态：按最坏风险阶段回写
    rank = {"M0": 0, "M1": 1, "M2": 2, "M3": 3, "M3+": 4}
    worst = snapshots.assign(_rank=snapshots["risk_stage"].map(rank)).groupby("loan_id")["_rank"].max()
    status_by_loan = {}
    for row in loans.itertuples(index=False):
        w = int(worst.get(row.loan_id, 0))
        if w >= 4:
            status_by_loan[row.loan_id] = "核销"
        elif w >= 2:
            status_by_loan[row.loan_id] = "逾期"
        elif month_index[row.loan_month] + row.term_months - 1 <= last_idx:
            status_by_loan[row.loan_id] = "结清"
        else:
            status_by_loan[row.loan_id] = "正常"

    return snapshots, status_by_loan


def _loss_event_table(
    snapshots: pd.DataFrame, months: list[str], rng: np.random.Generator
) -> pd.DataFrame:
    """为进入 M3+ 的贷款生成核销事件，并为部分贷款生成核销后回收事件。

    核销金额 = 首次 M3+ 时点的余额 × LGD（含 15% 噪声，上限为余额）。
    回收事件发生在核销之后，回收总额为核销金额的 5%~22%。
    """
    month_index = {m: i for i, m in enumerate(months)}
    last_idx = len(months) - 1
    columns = ["event_id", "loan_id", "event_month", "event_type", "amount"]

    m3 = snapshots[snapshots["risk_stage"] == "M3+"].sort_values("snapshot_month")
    first_m3 = m3.drop_duplicates("loan_id", keep="first")
    if first_m3.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict] = []
    write_seq = 0
    recovery_seq = 0

    for row in first_m3.itertuples(index=False):
        w_idx = month_index[row.snapshot_month]
        lgd = float(np.clip(LGD_ASSUMPTION * rng.uniform(0.85, 1.15), 0.20, 0.95))
        write_off = float(min(row.balance, round(row.balance * lgd, 2)))
        write_seq += 1
        rows.append(
            {
                "event_id": f"WR{write_seq:06d}",
                "loan_id": row.loan_id,
                "event_month": row.snapshot_month,
                "event_type": "核销",
                "amount": write_off,
            }
        )

        # 60% 的核销贷款在后续月份发生回收
        if rng.random() < 0.60 and write_off > 0:
            available = last_idx - w_idx
            if available <= 0:
                continue
            n_events = int(rng.integers(1, min(3, available) + 1))
            total_recovery = write_off * float(rng.uniform(0.05, 0.22))
            offsets = np.sort(rng.choice(np.arange(1, available + 1), size=n_events, replace=False))
            # 随机拆分回收金额
            weights = rng.uniform(0.5, 1.5, size=n_events)
            weights = weights / weights.sum()
            for offset, weight in zip(offsets, weights):
                recovery_seq += 1
                rows.append(
                    {
                        "event_id": f"RC{recovery_seq:06d}",
                        "loan_id": row.loan_id,
                        "event_month": months[w_idx + int(offset)],
                        "event_type": "回收",
                        "amount": round(float(total_recovery * weight), 2),
                    }
                )

    return pd.DataFrame(rows, columns=columns)


def build_database(
    customers: pd.DataFrame,
    loans: pd.DataFrame,
    snapshots: pd.DataFrame,
    loss_events: pd.DataFrame,
    db_path: Path = DB_PATH,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL.read_text(encoding="utf-8"))
        customers.to_sql("dim_customer", conn, if_exists="append", index=False)
        loans.to_sql("fact_loan", conn, if_exists="append", index=False)
        snapshots.to_sql("fact_risk_snapshot", conn, if_exists="append", index=False, chunksize=20_000)
        loss_events.to_sql("fact_loss_event", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()


def generate_all(
    n_loans: int = 6000,
    seed: int = 42,
) -> dict:
    ensure_dirs()
    rng = np.random.default_rng(seed)
    months = month_range(shift_month(DATA_END_MONTH, -(DATA_MONTHS - 1)), DATA_END_MONTH)

    n_customers = max(int(n_loans * 0.66), 100)
    customers = _customer_table(n_customers, rng)
    loans = _expand_loans(customers, n_loans, rng)
    loans["loan_month"] = _sample_months(loans, months, rng)
    loans["loan_date"] = [
        f"{m}-{int(rng.integers(1, 29)):02d}" for m in loans["loan_month"]
    ]
    loans["amount"] = np.round(
        np.clip(rng.lognormal(mean=np.log(110_000), sigma=0.50, size=len(loans)), 8_000, 600_000), 2
    )
    rating_rate_adj = loans["credit_rating"].map({"A": -0.030, "B": 0.0, "C": 0.020, "D": 0.050})
    loans["rate"] = np.round(
        np.clip(0.14 + rating_rate_adj + rng.normal(0, 0.008, len(loans)), 0.06, 0.24), 4
    )
    loans["term_months"] = rng.choice([6, 12, 24], size=len(loans), p=[0.22, 0.53, 0.25])
    loans["product"] = rng.choice(PRODUCTS, size=len(loans), p=PRODUCT_P)

    snapshots, status_by_loan = _snapshot_table(loans, months, rng)
    loss_events = _loss_event_table(snapshots, months, rng)
    loans["status"] = loans["loan_id"].map(status_by_loan).fillna("正常")

    loan_columns = [
        "loan_id",
        "customer_id",
        "customer_type",
        "loan_date",
        "amount",
        "term_months",
        "rate",
        "product",
        "status",
    ]
    loans_out = loans[loan_columns].copy()

    # 落盘 CSV（便于审阅）
    customers.to_csv(RAW_DIR / "dim_customer.csv", index=False, encoding="utf-8")
    loans_out.to_csv(RAW_DIR / "fact_loan.csv", index=False, encoding="utf-8")
    snapshots.to_csv(RAW_DIR / "fact_risk_snapshot.csv", index=False, encoding="utf-8")
    loss_events.to_csv(RAW_DIR / "fact_loss_event.csv", index=False, encoding="utf-8")

    build_database(customers, loans_out, snapshots, loss_events)

    return {
        "customers": len(customers),
        "loans": len(loans_out),
        "snapshots": len(snapshots),
        "loss_events": len(loss_events),
        "months": f"{months[0]} ~ {months[-1]}",
        "db": str(DB_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 RiskLens 演示数据")
    parser.add_argument("--loans", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = generate_all(n_loans=args.loans, seed=args.seed)
    for key, value in summary.items():
        print(f"{key:>10}: {value}")


if __name__ == "__main__":
    main()
