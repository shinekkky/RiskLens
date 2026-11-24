"""数据 Schema 语义注册表：供 Planner 检索表/字段、供 SQL 做安全白名单校验。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Tuple


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    dtype: str
    description: str
    pii: bool = False


@dataclass(frozen=True)
class TableSpec:
    name: str
    description: str
    grain: str
    columns: Tuple[ColumnSpec, ...]

    @property
    def column_names(self) -> FrozenSet[str]:
        return frozenset(c.name for c in self.columns)


def _c(name: str, dtype: str, desc: str, pii: bool = False) -> ColumnSpec:
    return ColumnSpec(name=name, dtype=dtype, description=desc, pii=pii)


TABLES: Dict[str, TableSpec] = {
    "dim_customer": TableSpec(
        name="dim_customer",
        description="客户维表（客户属性、行业、地区、评级）",
        grain="customer_id",
        columns=(
            _c("customer_id", "TEXT", "客户 ID", pii=True),
            _c("industry", "TEXT", "所属行业"),
            _c("region", "TEXT", "所属地区"),
            _c("channel", "TEXT", "获客渠道"),
            _c("credit_rating", "TEXT", "信用评级 A/B/C/D"),
            _c("register_date", "TEXT", "注册日期"),
        ),
    ),
    "fact_loan": TableSpec(
        name="fact_loan",
        description="放款事实表（贷款粒度）",
        grain="loan_id",
        columns=(
            _c("loan_id", "TEXT", "贷款 ID"),
            _c("customer_id", "TEXT", "客户 ID", pii=True),
            _c("customer_type", "TEXT", "放款时点客户类型：新客/老客/复贷"),
            _c("loan_date", "TEXT", "放款日期"),
            _c("amount", "REAL", "放款金额"),
            _c("term_months", "INTEGER", "期限（月）"),
            _c("rate", "REAL", "年化利率"),
            _c("product", "TEXT", "产品类型"),
            _c("status", "TEXT", "贷款状态：正常/逾期/结清/核销"),
        ),
    ),
    "fact_risk_snapshot": TableSpec(
        name="fact_risk_snapshot",
        description="风险快照事实表（贷款×月，月末观察）",
        grain="snapshot_month + loan_id",
        columns=(
            _c("snapshot_month", "TEXT", "快照月份 YYYY-MM"),
            _c("loan_id", "TEXT", "贷款 ID"),
            _c("due_amount", "REAL", "当期应还金额"),
            _c("overdue_amount", "REAL", "当期逾期金额"),
            _c("overdue_days", "INTEGER", "逾期天数"),
            _c("risk_stage", "TEXT", "风险阶段 M0/M1/M2/M3/M3+"),
            _c("balance", "REAL", "在贷余额 EAD"),
        ),
    ),
    "fact_loss_event": TableSpec(
        name="fact_loss_event",
        description="损失事件事实表（核销 / 核销后回收）",
        grain="event_id",
        columns=(
            _c("event_id", "TEXT", "事件 ID"),
            _c("loan_id", "TEXT", "贷款 ID"),
            _c("event_month", "TEXT", "事件月份 YYYY-MM"),
            _c("event_type", "TEXT", "事件类型：核销/回收"),
            _c("amount", "REAL", "事件金额"),
        ),
    ),
    "v_loan": TableSpec(
        name="v_loan",
        description="放款分析视图（贷款 + 客户属性）",
        grain="loan_id",
        columns=(
            _c("loan_id", "TEXT", "贷款 ID"),
            _c("customer_id", "TEXT", "客户 ID", pii=True),
            _c("customer_type", "TEXT", "客户类型"),
            _c("loan_date", "TEXT", "放款日期"),
            _c("loan_month", "TEXT", "放款月份"),
            _c("amount", "REAL", "放款金额"),
            _c("term_months", "INTEGER", "期限（月）"),
            _c("rate", "REAL", "年化利率"),
            _c("product", "TEXT", "产品类型"),
            _c("status", "TEXT", "贷款状态"),
            _c("industry", "TEXT", "行业"),
            _c("region", "TEXT", "地区"),
            _c("channel", "TEXT", "渠道"),
            _c("credit_rating", "TEXT", "信用评级"),
        ),
    ),
    "v_loan_risk": TableSpec(
        name="v_loan_risk",
        description="风险分析视图（风险快照 + 客户属性）",
        grain="snapshot_month + loan_id",
        columns=(
            _c("snapshot_month", "TEXT", "快照月份"),
            _c("loan_id", "TEXT", "贷款 ID"),
            _c("customer_id", "TEXT", "客户 ID", pii=True),
            _c("customer_type", "TEXT", "客户类型"),
            _c("loan_date", "TEXT", "放款日期"),
            _c("amount", "REAL", "放款金额"),
            _c("term_months", "INTEGER", "期限（月）"),
            _c("rate", "REAL", "年化利率"),
            _c("due_amount", "REAL", "应还金额"),
            _c("overdue_amount", "REAL", "逾期金额"),
            _c("overdue_days", "INTEGER", "逾期天数"),
            _c("risk_stage", "TEXT", "风险阶段"),
            _c("balance", "REAL", "在贷余额"),
            _c("industry", "TEXT", "行业"),
            _c("region", "TEXT", "地区"),
            _c("channel", "TEXT", "渠道"),
            _c("credit_rating", "TEXT", "信用评级"),
        ),
    ),
    "v_loss_month": TableSpec(
        name="v_loss_month",
        description="月度损失与运营视图（余额、利息收入、核销、回收 + 客户属性）",
        grain="month + 客户属性",
        columns=(
            _c("month", "TEXT", "月份"),
            _c("region", "TEXT", "地区"),
            _c("industry", "TEXT", "行业"),
            _c("customer_type", "TEXT", "客户类型"),
            _c("channel", "TEXT", "渠道"),
            _c("credit_rating", "TEXT", "信用评级"),
            _c("balance", "REAL", "月末在贷余额"),
            _c("interest_income", "REAL", "估算利息收入"),
            _c("write_off_amount", "REAL", "核销金额"),
            _c("recovery_amount", "REAL", "回收金额"),
        ),
    ),
}

ALLOWED_TABLES: FrozenSet[str] = frozenset(TABLES)
ALLOWED_COLUMNS: Dict[str, FrozenSet[str]] = {name: t.column_names for name, t in TABLES.items()}


def get_table(name: str) -> TableSpec:
    if name not in TABLES:
        raise KeyError(f"未注册的表：{name}")
    return TABLES[name]


def find_tables(keyword: str) -> list[TableSpec]:
    """按表名、描述或字段名做模糊检索（不区分大小写）。"""
    lowered = keyword.lower()
    matches: list[TableSpec] = []
    for spec in TABLES.values():
        haystack = " ".join(
            [spec.name, spec.description]
            + [f"{c.name} {c.description}" for c in spec.columns]
        ).lower()
        if lowered in haystack:
            matches.append(spec)
    return matches


def schema_context(tables: Tuple[str, ...] | list[str] | None = None) -> str:
    """构造给规划器/报告使用的 Schema 文本。"""
    names = tuple(tables) if tables else tuple(TABLES)
    lines = []
    for name in names:
        spec = TABLES[name]
        lines.append(f"- {name}（{spec.description}，粒度：{spec.grain}）")
        lines.append("  " + ", ".join(f"{c.name}:{c.dtype}" for c in spec.columns))
    return "\n".join(lines)
