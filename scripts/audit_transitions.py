"""审计贷款风险阶段的迁移是否合理。

用法（在项目根目录执行）：
    python scripts/audit_transitions.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 200)
pd.set_option("display.unicode.east_asian_width", True)

snapshots = pd.read_csv(RAW / "fact_risk_snapshot.csv")
loans = pd.read_csv(RAW / "fact_loan.csv", parse_dates=["loan_date"]).merge(
    pd.read_csv(RAW / "dim_customer.csv"), on="customer_id", how="left")
loss_events = pd.read_csv(RAW / "fact_loss_event.csv")
snapshots["snapshot_month"] = pd.to_datetime(
    snapshots["snapshot_month"] + "-01")

stage_map = {
    "M0": 0,
    "M1": 1,
    "M2": 2,
    "M3": 3,
    "M3+": 4,
}
snapshots["stage_num"] = snapshots["risk_stage"].map(stage_map)
snapshots = snapshots.sort_values(
    ["loan_id", "snapshot_month"])

# 每笔贷款的前一个月风险阶段
snapshots["prev_stage"] = (
    snapshots.groupby("loan_id")["stage_num"].shift(1))
snapshots["prev_days"] = (
    snapshots.groupby("loan_id")["overdue_days"].shift(1))
snapshots["prev_month"] = (
    snapshots.groupby("loan_id")["snapshot_month"].shift(1))
# 相邻两条快照相隔的自然月数，用于识别断档
snapshots["month_gap"] = (
    (snapshots["snapshot_month"].dt.year - snapshots["prev_month"].dt.year) * 12
    + (snapshots["snapshot_month"].dt.month - snapshots["prev_month"].dt.month)
)

print("\n========== 1. 风险阶段下降 ==========")
# 1. 风险阶段下降
stage_down = snapshots[
    snapshots["prev_stage"].notna()
    & (snapshots["stage_num"] < snapshots["prev_stage"])
]
print("阶段下降的快照条数:", len(stage_down))
print("涉及贷款数:", stage_down["loan_id"].nunique())

print("\n下降类型分布（前阶段 -> 后阶段）:")
down_type = (
    stage_down["prev_stage"].astype(int).astype(str)
    + " -> "
    + stage_down["stage_num"].astype(int).astype(str)
)
print(down_type.value_counts().sort_index().to_string())

print("\n下降时逾期天数是否同时下降（真回收 vs 标签跳变）:")
stage_down_ok = stage_down["overdue_days"] < stage_down["prev_days"]
stage_down_bad = stage_down["overdue_days"] >= stage_down["prev_days"]
print("  逾期天数确实下降（正常回收）:", int(stage_down_ok.sum()))
print("  逾期天数未下降（疑似标签错误）:", int(stage_down_bad.sum()))

print("\n跨断档的下降（相隔>1个月，不构成真实月度迁移）:",
      int((stage_down["month_gap"] > 1).sum()))

print("\n下降样本明细（最多 30 条）:")
cols = ["loan_id", "prev_month", "snapshot_month", "month_gap",
        "prev_stage", "stage_num", "prev_days", "overdue_days"]
print(
    stage_down[cols]
    .head(30)
    .rename(columns={
        "prev_month": "前月",
        "snapshot_month": "当前月",
        "month_gap": "间隔月",
        "prev_stage": "前阶段",
        "stage_num": "当前阶段",
        "prev_days": "前逾期天数",
        "overdue_days": "当前逾期天数",
    })
    .to_string(index=False)
)

print("\n========== 2. 风险阶段上升 ==========")
stage_up = snapshots[
    snapshots["prev_stage"].notna()
    & (snapshots["stage_num"] > snapshots["prev_stage"])
]
print("阶段上升的快照条数:", len(stage_up))
print("涉及贷款数:", stage_up["loan_id"].nunique())
up_type = (
    stage_up["prev_stage"].astype(int).astype(str)
    + " -> "
    + stage_up["stage_num"].astype(int).astype(str)
)
print("\n上升类型分布（前阶段 -> 后阶段）:")
print(up_type.value_counts().sort_index().to_string())
print("\n跨断档的上升:", int((stage_up["month_gap"] > 1).sum()))

print("\n========== 3. 阶段与逾期天数是否自洽 ==========")
# 阶段由逾期天数派生：0=M0, 1-30=M1, 31-60=M2, 61-90=M3, >90=M3+
def expect_stage(d: int) -> int:
    if d <= 0:
        return 0
    if d <= 30:
        return 1
    if d <= 60:
        return 2
    if d <= 90:
        return 3
    return 4


snapshots["expect_stage"] = snapshots["overdue_days"].map(expect_stage)
mismatch = snapshots[snapshots["expect_stage"] != snapshots["stage_num"]]
print("与逾期天数不自洽的快照:", len(mismatch),
      f"（占比 {len(mismatch) / len(snapshots):.4%}）")

print("\n========== 4. 快照月份连续性 ==========")
print("存在断档的快照条数:", int((snapshots["month_gap"] > 1).sum()))
print("存在断档的贷款数:",
      int(snapshots.loc[snapshots["month_gap"] > 1, "loan_id"].nunique()))
print("\n断档间隔分布（月）:")
print(snapshots.loc[snapshots["month_gap"] > 1, "month_gap"]
      .value_counts().sort_index().to_string())

print("\n========== 5. 阶段迁移矩阵 ==========")
matrix = pd.crosstab(
    snapshots["risk_stage"],
    snapshots["risk_stage"].groupby(snapshots["loan_id"]).shift(-1),
    dropna=False,
)
print(matrix.to_string())

print("\n========== 6. 首次进入各阶段的贷款数 ==========")
for stage in ["M1", "M2", "M3", "M3+"]:
    n = snapshots.loc[snapshots["risk_stage"] == stage, "loan_id"].nunique()
    print(f"  曾出现 {stage:<3}: {n}")

print("\n========== 7. 禁止迁移检查 ==========")
trans = snapshots[snapshots["prev_stage"].notna()]
forbidden = {
    "M0 直接跳到 M2/M3/M3+": (
        (trans["prev_stage"] == 0) & trans["stage_num"].isin([2, 3, 4])
    ).sum(),
    "M1 直接跳到 M3/M3+": (
        (trans["prev_stage"] == 1) & trans["stage_num"].isin([3, 4])
    ).sum(),
    "M2 直接跳到 M3+": (
        (trans["prev_stage"] == 2) & (trans["stage_num"] == 4)
    ).sum(),
    "M3+ 出现恢复": (
        (trans["prev_stage"] == 4) & (trans["stage_num"] < 4)
    ).sum(),
}
for name, n in forbidden.items():
    print(f"  {name}: {int(n)}  {'PASS' if n == 0 else 'FAIL'}")

print("\n========== 8. M3+ 持续性 ==========")
first_m3 = (
    snapshots.loc[snapshots["risk_stage"] == "M3+"]
    .groupby("loan_id")["snapshot_month"].min()
    .rename("first_m3_month")
)
after_first = snapshots.merge(first_m3, on="loan_id")
after_first = after_first[
    after_first["snapshot_month"] >= after_first["first_m3_month"]]
bad_after = after_first[after_first["risk_stage"] != "M3+"]
print("进入 M3+ 的贷款数:", len(first_m3))
print("进入后仍为非 M3+ 的快照数:", len(bad_after),
      "PASS" if len(bad_after) == 0 else "FAIL")
print("M3+ 贷款平均滞留月数:",
      round(after_first.groupby("loan_id").size().mean(), 2))

print("\n========== 9. 合同期末状态检查 ==========")
ended = snapshots.merge(
    loans[["loan_id", "term_months"]], on="loan_id", how="left")
at_end = ended[ended["mob"] >= ended["term_months"]]
changed_at_end = at_end[
    at_end["prev_stage"].notna()
    & (at_end["stage_num"] != at_end["prev_stage"])]
new_m3_at_end = at_end[
    at_end["prev_stage"].notna()
    & (at_end["prev_stage"] != 4)
    & (at_end["stage_num"] == 4)]
print("合同期末快照数（MOB >= 期限）:", len(at_end))
print("合同期末发生阶段变化的快照数:", len(changed_at_end),
      "PASS" if len(changed_at_end) == 0 else "FAIL")
print("合同期末新进入 M3+ 的快照数:", len(new_m3_at_end),
      "PASS" if len(new_m3_at_end) == 0 else "FAIL")

print("\n========== 10. 风险组差异（用贷款月控制观察时间） ==========")
loan_attr = loans.merge(first_m3, on="loan_id", how="left")
loan_attr["ever_m3plus"] = loan_attr["first_m3_month"].notna()
loan_attr["exposure_months"] = loan_attr["loan_id"].map(
    snapshots.groupby("loan_id").size())
loan_attr["anomaly_group"] = np.where(
    (loan_attr["region"] == "华东")
    & (loan_attr["industry"] == "住宿餐饮")
    & (loan_attr["customer_type"] == "新客"),
    "华东住宿餐饮新客",
    "其他",
)


def hazard_table(df: pd.DataFrame, key: str) -> pd.DataFrame:
    table = df.groupby(key).agg(
        loans=("loan_id", "nunique"),
        events=("ever_m3plus", "sum"),
        exposure=("exposure_months", "sum"),
    )
    table["rate_per_1000_months"] = (
        1000 * table["events"] / table["exposure"]).round(2)
    return table


print("\n按信用评级:")
print(hazard_table(loan_attr, "credit_rating").to_string())
print("\n按客户类型:")
print(hazard_table(loan_attr, "customer_type").to_string())
print("\n按异常组:")
print(hazard_table(loan_attr, "anomaly_group").to_string())

# 2026-08 前后：M3+ 需要连续 4 次恶化才能达到，异常期只有 3 个月数据，
# 因此用 M0 -> M1 和 M1+ 占比作为领先指标。
east_new_ids = set(loan_attr.loc[
    (loan_attr["region"] == "华东") & (loan_attr["customer_type"] == "新客"),
    "loan_id",
])
east = snapshots[snapshots["loan_id"].isin(east_new_ids)].copy()
east["period"] = np.where(
    east["snapshot_month"] >= pd.Timestamp("2026-08-01"),
    "2026-08 及以后", "2026-08 之前")
east["prev_stage"] = east.groupby("loan_id")["risk_stage"].shift(1)
m0 = east[east["prev_stage"] == "M0"]
print("\n2026-08 前后华东新客的领先指标:")
print("  M0 -> M1 月度发生率:")
print(
    m0.groupby("period").agg(
        n=("loan_id", "size"),
        to_m1=("risk_stage", lambda s: (s == "M1").mean()),
    ).round(4).to_string()
)
print("  M1+ 快照占比:")
print(
    east.assign(m1plus=east["risk_stage"] != "M0")
    .groupby("period")
    .agg(n=("loan_id", "size"), m1plus_share=("m1plus", "mean"))
    .round(4)
    .to_string()
)
print("  M3+ 快照占比:")
print(
    east.assign(m3plus=east["risk_stage"] == "M3+")
    .groupby("period")
    .agg(n=("loan_id", "size"), m3plus_share=("m3plus", "mean"))
    .round(4)
    .to_string()
)

print("\n========== 11. 损失事件检查 ==========")
write_off = loss_events[loss_events["event_type"] == "核销"].groupby("loan_id")["amount"].sum()
recovery = loss_events[loss_events["event_type"] == "回收"].groupby("loan_id")["amount"].sum()
loss_check = pd.DataFrame({"write_off": write_off, "recovery": recovery}).fillna(0.0)
print("核销事件数:", int((loss_events["event_type"] == "核销").sum()))
print("回收事件数:", int((loss_events["event_type"] == "回收").sum()))
print("回收总额超过核销额的贷款数:",
      int((loss_check["recovery"] > loss_check["write_off"] + 1e-6).sum()))
print("回收/核销金额比:",
      round(loss_check["recovery"].sum() / loss_check["write_off"].sum(), 4))

print("\n========== 12. 结论摘要 ==========")
print(f"  阶段下降 {len(stage_down)} 条，其中逾期天数同步下降 {int(stage_down_ok.sum())} 条")
print(f"  阶段上升 {len(stage_up)} 条")
print(f"  阶段-天数不自洽 {len(mismatch)} 条")
print(f"  跨断档迁移 {int((stage_down['month_gap'] > 1).sum() + (stage_up['month_gap'] > 1).sum())} 条")
print(f"  禁止迁移合计 {int(sum(forbidden.values()))} 条")
print(f"  M3+ 进入后仍为非 M3+ 的快照 {len(bad_after)} 条")
print(f"  合同期末发生阶段变化 {len(changed_at_end)} 条")
print(f"  合同期末新进入 M3+ {len(new_m3_at_end)} 条")
print("  零金额核销事件:",
      int(((loss_events["event_type"] == "核销") & (loss_events["amount"] <= 0)).sum()))
