"""贷款级 12 个月违约标签构建。

预测时点：贷款发放时点。
预测窗口：MOB1–MOB12。
样本范围：合同期限 >= 12 个月，且完整观察 MOB1–MOB12。
正样本：在 MOB1–MOB12 内首次进入 M3+，且首次进入时余额 > 0。
负样本：完整观察 MOB1–MOB12，且窗口内没有符合条件的 M3+。
不成熟或不符合期限要求的样本：default_12m 为空，不参与训练。

注意：fact_loan.status 是贷款生命周期结束后的最终状态，
不能用作放款时点的特征或 12 个月标签。
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import DATA_DIR, DB_PATH

PROCESSED_DIR = DATA_DIR / "processed"
LABEL_PATH = PROCESSED_DIR / "loan_labels.csv"
AUDIT_PATH = PROCESSED_DIR / "label_audit.json"

LABEL_COLUMNS = [
    "loan_id",
    "customer_id",
    "loan_date",
    "term_months",
    "default_12m",
    "first_default_mob",
    "first_default_month",
    "observation_months",
    "label_status",
]

STATUS_POSITIVE = "eligible_positive"
STATUS_NEGATIVE = "eligible_negative"
STATUS_SHORT_TERM = "excluded_short_term"
STATUS_IMMATURE = "excluded_immature"
STATUS_NO_EXPOSURE = "excluded_no_exposure"


def load_source(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """从 SQLite 读取贷款与风险快照。"""
    conn = sqlite3.connect(db_path)
    try:
        loans = pd.read_sql_query(
            "SELECT loan_id, customer_id, loan_date, term_months FROM fact_loan",
            conn,
        )
        snapshots = pd.read_sql_query(
            "SELECT loan_id, mob, snapshot_month, risk_stage, balance "
            "FROM fact_risk_snapshot",
            conn,
        )
    finally:
        conn.close()
    return loans, snapshots


def build_loan_labels(db_path: Path = DB_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """构建标签表并返回审计摘要。"""
    loans, snapshots = load_source(db_path)

    # 只关注预测窗口内的快照
    window = snapshots[(snapshots["mob"] >= 1) & (snapshots["mob"] <= 12)]

    observation = (
        window.groupby("loan_id")["mob"].nunique().rename("observation_months")
    )
    labels = loans.merge(observation, on="loan_id", how="left")
    labels["observation_months"] = (
        labels["observation_months"].fillna(0).astype(int))

    # 窗口内首次进入 M3+；balance 仅用于审计，不写入正式标签 CSV
    m3 = window[window["risk_stage"] == "M3+"].sort_values(["loan_id", "mob"])
    first_m3 = (
        m3.groupby("loan_id", as_index=False)
        .first()[["loan_id", "mob", "snapshot_month", "balance"]]
        .rename(
            columns={
                "mob": "first_default_mob",
                "snapshot_month": "first_default_month",
                "balance": "first_default_balance",
            }
        )
    )
    labels = labels.merge(first_m3, on="loan_id", how="left")

    meets_term = labels["term_months"] >= 12
    has_full_window = labels["observation_months"] == 12
    eligible = meets_term & has_full_window

    first_balance = labels["first_default_balance"]
    positive = eligible & first_balance.gt(0).fillna(False)
    no_exposure = eligible & first_balance.le(0).fillna(False)
    negative = eligible & ~positive & ~no_exposure

    # 默认先标记为观察期不足，再逐类覆盖
    labels["label_status"] = STATUS_IMMATURE
    labels.loc[~meets_term, "label_status"] = STATUS_SHORT_TERM
    labels.loc[negative, "label_status"] = STATUS_NEGATIVE
    labels.loc[positive, "label_status"] = STATUS_POSITIVE
    labels.loc[no_exposure, "label_status"] = STATUS_NO_EXPOSURE

    labels["default_12m"] = pd.NA
    labels.loc[negative, "default_12m"] = 0
    labels.loc[positive, "default_12m"] = 1
    labels["default_12m"] = labels["default_12m"].astype("Int64")
    labels["first_default_mob"] = labels["first_default_mob"].astype("Int64")

    labels = labels.sort_values("loan_id").reset_index(drop=True)

    data_end_month = str(snapshots["snapshot_month"].max())
    audit = build_audit(labels, db_path=db_path, data_end_month=data_end_month)
    return labels, audit


def build_audit(
    labels: pd.DataFrame,
    db_path: Path = DB_PATH,
    data_end_month: str | None = None,
) -> dict[str, Any]:
    """生成标签审计摘要。"""
    status_counts = labels["label_status"].value_counts().to_dict()
    eligible = labels[
        labels["label_status"].isin([STATUS_POSITIVE, STATUS_NEGATIVE])]
    positive = labels[labels["label_status"] == STATUS_POSITIVE]
    negative = labels[labels["label_status"] == STATUS_NEGATIVE]

    mob_dist = (
        positive["first_default_mob"]
        .value_counts()
        .sort_index()
        .rename_axis("first_default_mob")
        .reset_index(name="loan_count")
    )

    return {
        "definition": {
            "sample_unit": "loan",
            "prediction_time": "loan_origination",
            "prediction_window": "MOB1-MOB12",
            "positive": "first M3+ within MOB1-MOB12 with balance > 0",
            "negative": "complete MOB1-MOB12 observation with no qualifying M3+",
            "ineligible": (
                "term_months < 12, incomplete MOB1-MOB12 observation, "
                "or M3+ without positive balance"
            ),
        },
        "db_path": str(db_path),
        "data_end_month": data_end_month,
        "total_loans": int(len(labels)),
        "eligible_total": int(len(eligible)),
        "positive": int(len(positive)),
        "negative": int(len(negative)),
        "positive_rate": round(
            float(len(positive)) / len(eligible), 6) if len(eligible) else 0.0,
        "excluded_total": int(len(labels) - len(eligible)),
        "excluded_short_term": int(
            (labels["label_status"] == STATUS_SHORT_TERM).sum()),
        "excluded_immature": int(
            (labels["label_status"] == STATUS_IMMATURE).sum()),
        "excluded_no_exposure": int(
            (labels["label_status"] == STATUS_NO_EXPOSURE).sum()),
        "label_status_counts": {
            str(key): int(value) for key, value in status_counts.items()},
        "positive_first_default_mob": {
            int(row.first_default_mob): int(row.loan_count)
            for row in mob_dist.itertuples(index=False)
        },
    }


def write_outputs(
    labels: pd.DataFrame,
    audit: dict[str, Any],
    output_dir: Path = PROCESSED_DIR,
) -> tuple[Path, Path]:
    """写出标签 CSV 与审计 JSON。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    label_path = output_dir / LABEL_PATH.name
    audit_path = output_dir / AUDIT_PATH.name

    labels[LABEL_COLUMNS].to_csv(label_path, index=False, encoding="utf-8")
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return label_path, audit_path


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 12 个月违约标签")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite 数据库路径")
    parser.add_argument(
        "--output-dir", type=Path, default=PROCESSED_DIR, help="输出目录")
    args = parser.parse_args()

    labels, audit = build_loan_labels(args.db)
    label_path, audit_path = write_outputs(labels, audit, args.output_dir)

    print("标签构建完成")
    print(f"  样本总数: {audit['total_loans']}")
    print(f"  有效样本: {audit['eligible_total']}")
    print(f"  正样本: {audit['positive']}")
    print(f"  负样本: {audit['negative']}")
    print(f"  正样本率: {audit['positive_rate']:.4%}")
    print(f"  排除样本: {audit['excluded_total']}")
    print(f"    期限不足 12 个月: {audit['excluded_short_term']}")
    print(f"    观察期不完整: {audit['excluded_immature']}")
    print(f"    首次 M3+ 无正余额: {audit['excluded_no_exposure']}")
    print(f"  标签文件: {label_path}")
    print(f"  审计文件: {audit_path}")


if __name__ == "__main__":
    main()
