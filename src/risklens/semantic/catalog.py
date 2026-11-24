"""指标语义层：统一信贷风险指标口径、来源、维度与口径限制。

设计目标
--------
1. **口径唯一**：每个指标只在目录中定义一次，SQL 生成、工具、报告、测试共用。
2. **可追溯**：记录指标来源视图、时间字段、支持维度、业务归属与口径限制。
3. **业务统一**：只保留信贷风险指标，按业务规模 / 资产质量 / 损失表现 /
   客群结构 / 运营效率五类组织，避免消费金融与信用保险口径混用。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple


DIRECTION_HIGHER_IS_WORSE = "higher_is_worse"
DIRECTION_LOWER_IS_WORSE = "lower_is_worse"
DIRECTION_HIGHER_IS_BETTER = "higher_is_better"

DIRECTION_LABELS = {
    DIRECTION_HIGHER_IS_WORSE: "越高越差",
    DIRECTION_LOWER_IS_WORSE: "越低越差",
    DIRECTION_HIGHER_IS_BETTER: "越高越好",
}

CATEGORY_BUSINESS_SCALE = "业务规模"
CATEGORY_ASSET_QUALITY = "资产质量"
CATEGORY_LOSS = "损失表现"
CATEGORY_PORTFOLIO = "客群结构"
CATEGORY_OPERATION = "运营效率"

CATEGORY_ORDER = (
    CATEGORY_BUSINESS_SCALE,
    CATEGORY_ASSET_QUALITY,
    CATEGORY_LOSS,
    CATEGORY_PORTFOLIO,
    CATEGORY_OPERATION,
)


@dataclass(frozen=True)
class Metric:
    metric_id: str
    metric_name: str
    category: str
    description: str
    formula: str
    source_tables: Tuple[str, ...]
    dimensions: Tuple[str, ...]
    time_grain: str
    unit: str
    direction: str
    caveats: Tuple[str, ...] = ()
    owner: str = "风险管理部"
    formula_sql: str = ""
    time_expr: str = ""
    aliases: Tuple[str, ...] = ()
    computation: str = "sql"          # sql / python
    benchmark: Optional[float] = None

    # ---- 兼容旧接口的只读属性（新代码应优先使用 metric_id） ----
    @property
    def key(self) -> str:
        return self.metric_id

    @property
    def name(self) -> str:
        return self.metric_name

    @property
    def source(self) -> str:
        return self.source_tables[0]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["dimensions"] = list(self.dimensions)
        data["source_tables"] = list(self.source_tables)
        data["caveats"] = list(self.caveats)
        data["aliases"] = list(self.aliases)
        data["direction_label"] = DIRECTION_LABELS.get(self.direction, self.direction)
        return data


# 指标来源视图统一暴露的维度列
DIM_COLUMNS = ("region", "industry", "customer_type", "channel", "credit_rating")

_RISK_VIEW = "v_loan_risk"
_LOAN_VIEW = "v_loan"
_LOSS_VIEW = "v_loss_month"


METRICS: Dict[str, Metric] = {
    # ==================== 业务规模 ====================
    "loan_amount": Metric(
        metric_id="loan_amount",
        metric_name="放款金额",
        category=CATEGORY_BUSINESS_SCALE,
        description="统计期内新发放贷款金额合计",
        formula="SUM(amount)",
        formula_sql="SUM(amount)",
        source_tables=(_LOAN_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="元",
        direction=DIRECTION_HIGHER_IS_BETTER,
        caveats=("按放款日期归月，反映新增业务规模，不代表在贷规模。",),
        owner="业务发展部",
        time_expr="substr(loan_date, 1, 7)",
        aliases=("放款金额", "放款额", "贷款金额", "新增放款", "业务规模", "loan_amount"),
    ),
    "loan_count": Metric(
        metric_id="loan_count",
        metric_name="贷款笔数",
        category=CATEGORY_BUSINESS_SCALE,
        description="统计期内新发放贷款笔数（去重 loan_id）",
        formula="COUNT(DISTINCT loan_id)",
        formula_sql="COUNT(DISTINCT loan_id)",
        source_tables=(_LOAN_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="笔",
        direction=DIRECTION_HIGHER_IS_BETTER,
        caveats=("按放款日期归月，同一客户可有多笔贷款。",),
        owner="业务发展部",
        time_expr="substr(loan_date, 1, 7)",
        aliases=("放款笔数", "贷款笔数", "笔数", "单量", "loan_count"),
    ),
    "balance_outstanding": Metric(
        metric_id="balance_outstanding",
        metric_name="在贷余额",
        category=CATEGORY_BUSINESS_SCALE,
        description="月末快照时点的在贷本金余额，等于 EAD 口径",
        formula="SUM(balance)",
        formula_sql="SUM(balance)",
        source_tables=(_RISK_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="元",
        direction=DIRECTION_HIGHER_IS_BETTER,
        caveats=("时点指标：观察点为月末快照。", "余额为剩余本金，不含应计利息。"),
        owner="业务发展部",
        time_expr="snapshot_month",
        aliases=("在贷余额", "贷款余额", "余额", "EAD", "balance"),
    ),
    # ==================== 资产质量 ====================
    "overdue_rate": Metric(
        metric_id="overdue_rate",
        metric_name="逾期率（金额口径）",
        category=CATEGORY_ASSET_QUALITY,
        description="统计期间内逾期金额占应还金额的比例",
        formula="overdue_amount / due_amount",
        formula_sql="SUM(overdue_amount) * 1.0 / NULLIF(SUM(due_amount), 0)",
        source_tables=(_RISK_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "金额口径：分子为逾期金额，分母为当期应还金额；不是贷款笔数口径。",
            "贷款×月快照口径，观察点为月末；同一贷款在存续期内会被多次计入。",
            "如需笔数口径请使用 overdue_loan_rate。",
        ),
        owner="风险管理部",
        benchmark=0.035,
        time_expr="snapshot_month",
        aliases=("逾期率", "金额逾期率", "逾期率金额口径", "overdue", "overdue_rate"),
    ),
    "overdue_loan_rate": Metric(
        metric_id="overdue_loan_rate",
        metric_name="逾期贷款率（笔数口径）",
        category=CATEGORY_ASSET_QUALITY,
        description="月末存在逾期的贷款笔数占在贷贷款笔数的比例",
        formula="逾期贷款笔数 / 在贷贷款笔数",
        formula_sql=(
            "SUM(CASE WHEN overdue_amount > 0 THEN 1 ELSE 0 END) * 1.0 "
            "/ NULLIF(COUNT(*), 0)"
        ),
        source_tables=(_RISK_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "笔数口径：每笔贷款在每个月末快照中只计一次。",
            "只区分是否逾期，不区分逾期天数与金额大小。",
        ),
        owner="风险管理部",
        time_expr="snapshot_month",
        aliases=("逾期贷款率", "笔数逾期率", "逾期笔数占比", "overdue_loan_rate"),
    ),
    "m1_plus_rate": Metric(
        metric_id="m1_plus_rate",
        metric_name="M1+ 逾期率",
        category=CATEGORY_ASSET_QUALITY,
        description="逾期 30 天及以上贷款余额占总在贷余额的比例",
        formula="逾期天数 >= 30 的在贷余额 / 总在贷余额",
        formula_sql=(
            "SUM(CASE WHEN overdue_days >= 30 THEN balance ELSE 0 END) * 1.0 "
            "/ NULLIF(SUM(balance), 0)"
        ),
        source_tables=(_RISK_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "M1+ 定义为逾期天数 >= 30 天。",
            "观察时点为月末快照；分母为总在贷余额（EAD）。",
        ),
        owner="风险管理部",
        benchmark=0.02,
        time_expr="snapshot_month",
        aliases=("M1+", "M1+逾期率", "早期逾期率", "m1_plus", "m1_plus_rate"),
    ),
    "m3_plus_rate": Metric(
        metric_id="m3_plus_rate",
        metric_name="M3+ 不良率",
        category=CATEGORY_ASSET_QUALITY,
        description="逾期 90 天及以上贷款余额占总在贷余额的比例，反映实质性坏账水平",
        formula="逾期天数 >= 90 的在贷余额 / 总在贷余额",
        formula_sql=(
            "SUM(CASE WHEN overdue_days >= 90 THEN balance ELSE 0 END) * 1.0 "
            "/ NULLIF(SUM(balance), 0)"
        ),
        source_tables=(_RISK_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "M3+ 定义为逾期天数 >= 90 天。",
            "观察时点为月末快照；分母为总在贷余额（EAD），不是应还金额。",
        ),
        owner="风险管理部",
        benchmark=0.012,
        time_expr="snapshot_month",
        aliases=("M3+", "M3+不良率", "M3+率", "严重逾期率", "m3_plus", "m3_plus_rate"),
    ),
    "npl_rate": Metric(
        metric_id="npl_rate",
        metric_name="不良率",
        category=CATEGORY_ASSET_QUALITY,
        description="以 M3 / M3+ 作为不良代理的不良贷款余额占比",
        formula="(M3 + M3+) 在贷余额 / 总在贷余额",
        formula_sql=(
            "SUM(CASE WHEN risk_stage IN ('M3', 'M3+') THEN balance ELSE 0 END) * 1.0 "
            "/ NULLIF(SUM(balance), 0)"
        ),
        source_tables=(_RISK_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "本数据集没有五级分类字段，以 M3 / M3+ 作为不良的代理口径。",
            "M3 为逾期 61~90 天，M3+ 为逾期 90 天以上。",
            "观察时点为月末快照；分母为总在贷余额。",
        ),
        owner="风险管理部",
        time_expr="snapshot_month",
        aliases=("不良率", "不良贷款率", "NPL", "npl_rate"),
    ),
    # ==================== 损失表现 ====================
    "write_off_rate": Metric(
        metric_id="write_off_rate",
        metric_name="核销率",
        category=CATEGORY_LOSS,
        description="当期核销金额占期末在贷余额的比例（未年化）",
        formula="当期核销金额 / 期末在贷余额",
        formula_sql="SUM(write_off_amount) * 1.0 / NULLIF(SUM(balance), 0)",
        source_tables=(_LOSS_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "未年化；跨期比较需结合业务规模变化。",
            "分母采用月末在贷余额，而非期初余额或平均余额。",
        ),
        owner="资产保全部",
        time_expr="month",
        aliases=("核销率", "核销", "write_off", "write_off_rate"),
    ),
    "net_loss_rate": Metric(
        metric_id="net_loss_rate",
        metric_name="净损失率",
        category=CATEGORY_LOSS,
        description="(当期核销金额 - 当期回收金额) / 期末在贷余额（未年化）",
        formula="(核销金额 - 回收金额) / 期末在贷余额",
        formula_sql=(
            "(SUM(write_off_amount) - SUM(recovery_amount)) * 1.0 "
            "/ NULLIF(SUM(balance), 0)"
        ),
        source_tables=(_LOSS_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "未年化；核销与回收存在时间错配。",
            "回收金额仅统计核销后回收，不含正常还款。",
        ),
        owner="资产保全部",
        time_expr="month",
        aliases=("净损失率", "净损失", "net_loss", "net_loss_rate"),
    ),
    "expected_loss": Metric(
        metric_id="expected_loss",
        metric_name="预期损失（EL）",
        category=CATEGORY_LOSS,
        description="按 PD × LGD × EAD 估算的组合预期信用损失",
        formula="PD × LGD × EAD",
        formula_sql="",
        source_tables=(_RISK_VIEW, "fact_loss_event"),
        dimensions=("region", "industry", "customer_type", "channel", "credit_rating"),
        time_grain="month",
        unit="元",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "PD：评级维度 12 个月滚动违约率，按期末 EAD 加权。",
            "LGD：1 - 历史回收率；历史不足时使用 55% 缺省假设。",
            "EAD：期末在贷余额（剩余本金）。",
            "组合级估算，不是逐笔精算；不能直接用于监管资本计量。",
        ),
        owner="风险管理部",
        computation="python",
        time_expr="snapshot_month",
        aliases=("预期损失", "EL", "预期信用损失", "expected_loss"),
    ),
    # ==================== 客群结构 ====================
    "new_customer_ratio": Metric(
        metric_id="new_customer_ratio",
        metric_name="新客放款占比",
        category=CATEGORY_PORTFOLIO,
        description="新客放款金额占总放款金额的比例，衡量业务增长结构",
        formula="新客放款金额 / 总放款金额",
        formula_sql=(
            "SUM(CASE WHEN customer_type = '新客' THEN amount ELSE 0 END) * 1.0 "
            "/ NULLIF(SUM(amount), 0)"
        ),
        source_tables=(_LOAN_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "新客按放款时点口径，不是当前客户状态。",
            "占比上升本身不必然代表风险上升，需结合新客逾期表现判断。",
        ),
        owner="业务发展部",
        time_expr="substr(loan_date, 1, 7)",
        aliases=("新客放款占比", "新客占比", "新客比例", "new_customer_ratio"),
    ),
    "industry_hhi": Metric(
        metric_id="industry_hhi",
        metric_name="行业集中度 HHI",
        category=CATEGORY_PORTFOLIO,
        description="各行业放款份额平方和 × 10000，反映组合集中风险",
        formula="Σ(行业放款份额²) × 10000",
        formula_sql="",
        source_tables=(_LOAN_VIEW,),
        dimensions=("region", "customer_type", "channel", "credit_rating"),
        time_grain="month",
        unit="",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=(
            "按放款金额份额计算，不是余额份额。",
            "HHI < 1500 低集中，1500~2500 中度集中，>= 2500 高度集中。",
        ),
        owner="风险管理部",
        computation="python",
        time_expr="substr(loan_date, 1, 7)",
        aliases=("行业集中度", "集中度", "HHI", "industry_hhi"),
    ),
    "industry_cr3": Metric(
        metric_id="industry_cr3",
        metric_name="行业 CR3",
        category=CATEGORY_PORTFOLIO,
        description="放款金额排名前三的行业份额合计",
        formula="前三大行业放款金额 / 总放款金额",
        formula_sql="",
        source_tables=(_LOAN_VIEW,),
        dimensions=("region", "customer_type", "channel", "credit_rating"),
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_WORSE,
        caveats=("按放款金额份额计算。", "CR3 只反映头部集中度，不能替代 HHI。"),
        owner="风险管理部",
        computation="python",
        time_expr="substr(loan_date, 1, 7)",
        aliases=("CR3", "行业CR3", "前三大行业集中度", "industry_cr3"),
    ),
    # ==================== 运营效率 ====================
    "collection_rate": Metric(
        metric_id="collection_rate",
        metric_name="回款率",
        category=CATEGORY_OPERATION,
        description="当期应还金额中未形成逾期的比例，近似回款效率",
        formula="(应还金额 - 逾期金额) / 应还金额",
        formula_sql=(
            "(SUM(due_amount) - SUM(overdue_amount)) * 1.0 "
            "/ NULLIF(SUM(due_amount), 0)"
        ),
        source_tables=(_RISK_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_BETTER,
        caveats=(
            "用（应还 - 逾期）/ 应还近似，不是现金流实收口径。",
            "未考虑提前还款、展期与减免。",
        ),
        owner="运营管理部",
        time_expr="snapshot_month",
        aliases=("回款率", "collection", "collection_rate"),
    ),
    "recovery_rate": Metric(
        metric_id="recovery_rate",
        metric_name="客户回收率",
        category=CATEGORY_OPERATION,
        description="核销后回收金额占当期核销金额的比例",
        formula="回收金额 / 核销金额",
        formula_sql="SUM(recovery_amount) * 1.0 / NULLIF(SUM(write_off_amount), 0)",
        source_tables=(_LOSS_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_BETTER,
        caveats=(
            "回收存在滞后，当期回收率可能受历史核销影响。",
            "仅统计核销后回收，不含正常还款。",
        ),
        owner="资产保全部",
        time_expr="month",
        aliases=("客户回收率", "回收率", "催收回收率", "recovery", "recovery_rate"),
    ),
    "risk_adjusted_return": Metric(
        metric_id="risk_adjusted_return",
        metric_name="风险调整收益",
        category=CATEGORY_OPERATION,
        description="(利息收入 - 净损失) / 期末在贷余额，衡量风险调整后的组合回报",
        formula="(利息收入 - (核销 - 回收)) / 期末在贷余额",
        formula_sql=(
            "(SUM(interest_income) - (SUM(write_off_amount) - SUM(recovery_amount))) * 1.0 "
            "/ NULLIF(SUM(balance), 0)"
        ),
        source_tables=(_LOSS_VIEW,),
        dimensions=DIM_COLUMNS,
        time_grain="month",
        unit="%",
        direction=DIRECTION_HIGHER_IS_BETTER,
        caveats=(
            "利息收入按 余额 × 年化利率 / 12 估算，未扣除资金成本与运营成本。",
            "未年化；净损失使用当期核销减回收，存在时间错配。",
        ),
        owner="风险管理部",
        time_expr="month",
        aliases=("风险调整收益", "风险调整后收益", "RAR", "risk_adjusted_return"),
    ),
}

DIM_LABELS = {
    "region": "地区",
    "industry": "行业",
    "customer_type": "客户类型",
    "channel": "渠道",
    "credit_rating": "信用评级",
}

DIM_VALUES = {
    "region": ("华东", "华南", "华北", "华中", "西部"),
    "industry": ("制造业", "批发零售", "住宿餐饮", "交通运输", "信息技术", "房地产建筑"),
    "customer_type": ("新客", "老客", "复贷"),
    "channel": ("线上", "线下", "合作渠道"),
    "credit_rating": ("A", "B", "C", "D"),
}

# 支持分子/分母拆解的比率型指标，用于归因
RATE_COMPONENTS = {
    "overdue_rate",
    "overdue_loan_rate",
    "m1_plus_rate",
    "m3_plus_rate",
    "npl_rate",
    "new_customer_ratio",
    "collection_rate",
    "write_off_rate",
    "net_loss_rate",
    "recovery_rate",
    "risk_adjusted_return",
}


def get_metric(metric_id: str) -> Metric:
    if metric_id not in METRICS:
        raise KeyError(f"未定义的指标：{metric_id}")
    return METRICS[metric_id]


def list_metrics(category: Optional[str] = None) -> list[dict]:
    metrics = METRICS.values()
    if category:
        metrics = [m for m in metrics if m.category == category]
    return [m.to_dict() for m in metrics]


def metrics_by_category() -> dict[str, list[Metric]]:
    result: dict[str, list[Metric]] = {category: [] for category in CATEGORY_ORDER}
    for metric in METRICS.values():
        result.setdefault(metric.category, []).append(metric)
    return result


def find_metric(text: str) -> Optional[Metric]:
    """按别名做最长匹配，避免「不良率」被「M3+ 不良率」或反之误判。"""
    lowered = text.lower()
    best: Optional[Metric] = None
    best_len = 0
    for metric in METRICS.values():
        for alias in metric.aliases:
            if alias.lower() in lowered and len(alias) > best_len:
                best = metric
                best_len = len(alias)
    return best


def metric_catalog_text(include_caveats: bool = False) -> str:
    """构造给 LLM Planner 的指标目录文本。"""
    lines: list[str] = []
    for category in CATEGORY_ORDER:
        metrics = metrics_by_category().get(category, [])
        if not metrics:
            continue
        lines.append(f"## {category}")
        for metric in metrics:
            line = (
                f"- {metric.metric_id}（{metric.metric_name}，单位 {metric.unit or '-'}，"
                f"方向 {metric.direction}，粒度 {metric.time_grain}，"
                f"维度 {list(metric.dimensions)}）：{metric.description}"
            )
            if include_caveats:
                line += "；口径限制：" + "；".join(metric.caveats)
            lines.append(line)
    return "\n".join(lines)


def dimension_catalog_text() -> str:
    return "\n".join(
        f"- {dim}（{DIM_LABELS[dim]}）：{', '.join(values)}"
        for dim, values in DIM_VALUES.items()
    )
