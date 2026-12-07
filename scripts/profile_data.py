"""数据画像脚本：检查 RiskLens 原始贷款与风险快照数据的质量与成熟度。

用法（在项目根目录执行）：
    python scripts/profile_data.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 200)
pd.set_option("display.unicode.east_asian_width", True)

# ---------- 加载数据 ----------
loans = pd.read_csv(RAW / "fact_loan.csv", parse_dates=["loan_date"])
snapshots = pd.read_csv(RAW / "fact_risk_snapshot.csv")

print("\n========== 1. 数据表规模 ==========")
print(f"loans     行数={len(loans):>6}  字段: {', '.join(loans.columns)}")
print(f"snapshots 行数={len(snapshots):>6}  字段: {', '.join(snapshots.columns)}")

# 后续分组、窗口判断需要用到放款月份
loans["loan_month"] = loans["loan_date"].dt.to_period("M").astype(str)

print("\n========== 2. 时间范围 ==========")
print("放款日期:", loans["loan_date"].min().date(), "~", loans["loan_date"].max().date())
print("快照月份:", snapshots["snapshot_month"].min(), "~", snapshots["snapshot_month"].max())
# 观察期截止日取最后一个快照月份的月末
data_end = pd.Period(snapshots["snapshot_month"].max(), freq="M").end_time.normalize()
print("观察期截止日:", data_end.date())

print("\n========== 3. 字段类型 ==========")
print("loans:")
print(loans.dtypes.to_string())
print("\nsnapshots:")
print(snapshots.dtypes.to_string())

print("\n========== 4. 贷款金额与期限 ==========")
print(loans["amount"].describe().round(2).to_string())
print("\n期限分布（月）:")
print(loans["term_months"].value_counts().sort_index().to_string())
print("\n产品分布:")
print(loans["product"].value_counts().to_string())

print("\n========== 5. 风险阶段分布 ==========")
stage_counts = snapshots["risk_stage"].value_counts()
print(stage_counts.to_string())
print("\n占比:")
print((stage_counts / len(snapshots)).round(4).to_string())

print("\n========== 6. 缺失值检查 ==========")
for name, df in (("loans", loans), ("snapshots", snapshots)):
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print(f"{name}: 无缺失值")
    else:
        print(f"{name}:")
        print(missing.to_string())

print("\n========== 7. 每笔贷款快照数量 ==========")
snapshot_counts = snapshots.groupby("loan_id").size()
print(snapshot_counts.describe())
print("\n快照数量频数:")
print(snapshot_counts.value_counts().sort_index())

print("\n========== 8. 首次进入 M3+ ==========")
m3 = snapshots[snapshots["risk_stage"] == "M3+"]
first_m3 = m3.groupby("loan_id")["snapshot_month"].min()
print("首次进入 M3+ 的贷款数:", first_m3.shape[0])

print("\n========== 9. 完整12个月观察期 ==========")
# 这里采用放款日满12个月后才算完整观察期
loans["end_12m"] = (
    loans["loan_date"] + pd.DateOffset(months=12)
)
loans["has_full_12m"] = loans["end_12m"] <= data_end
print(loans["has_full_12m"].value_counts())
mature = loans[loans["has_full_12m"]].copy()
print("完整观察期贷款数:", len(mature))
print("完整观察期占比:", round(len(mature) / len(loans), 4))

print("\n========== 10. 成熟样本违约情况 ==========")
# 违约标签：放款后的 12 个自然月内是否出现过 M3+
# （按自然月窗口 0~11 个月计数，避免用快照月份的月初日期直接和放款日比较）
m3_hist = m3.merge(loans[["loan_id", "loan_date", "end_12m"]], on="loan_id", how="left")
m3_hist["snapshot_dt"] = pd.to_datetime(m3_hist["snapshot_month"], format="%Y-%m")
m3_hist["months_since_loan"] = (
    (m3_hist["snapshot_dt"].dt.year - m3_hist["loan_date"].dt.year) * 12
    + (m3_hist["snapshot_dt"].dt.month - m3_hist["loan_date"].dt.month)
)
first_m3_12m = (
    m3_hist.loc[m3_hist["months_since_loan"].between(0, 11)]
    .groupby("loan_id")["snapshot_month"]
    .min()
)
mature["default_12m"] = mature["loan_id"].isin(first_m3_12m.index)
print("成熟样本数:", len(mature))
print("12个月内进入 M3+ 的贷款数:", int(mature["default_12m"].sum()))
print("成熟样本违约比例:", round(mature["default_12m"].mean(), 4))
late = mature["loan_id"].isin(first_m3.index) & ~mature["loan_id"].isin(first_m3_12m.index)
print("注: 首次 M3+ 晚于 12 个月窗口、已被排除的成熟贷款:", int(late.sum()))

print("\n========== 11. 按放款月份统计 ==========")
monthly = loans.groupby("loan_month").agg(
    loan_count=("loan_id", "nunique"),
    mature_count=("has_full_12m", "sum"),
)
print(monthly.to_string())

print("\n========== 12. 数据完整性 ==========")
loan_ids = set(loans["loan_id"])
snapshot_ids = set(snapshots["loan_id"])
print("没有快照的贷款:", len(loan_ids - snapshot_ids))
print("快照中不存在于贷款表的贷款:", len(snapshot_ids - loan_ids))
print(
    "重复贷款记录:",
    loans["loan_id"].duplicated().sum())
print(
    "重复贷款月份快照:",
    snapshots.duplicated(["loan_id", "snapshot_month"]).sum())

print("\n========== 13. 按成熟样本检查违约标签 ==========")
print(
    mature.groupby("loan_month")["default_12m"]
    .agg(["count", "sum", "mean"])
    .round(4)
    .to_string()
)
