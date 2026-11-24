"""统计分析：趋势、异常、归因、集中度、损失、验证、洞察。"""
from .anomaly import anomaly_summary, ewma_control_chart, flag_anomalies, robust_zscore
from .attribution import (
    amount_contribution,
    decompose_by_customer_group,
    decompose_rate_change,
    industry_risk_premium,
    top_risk_customers,
)
from .concentration import concentration_summary, cr_n, hhi, level
from .insights import build_insights
from .loss import aggregate_expected_loss, compute_expected_loss
from .statistics import relative_change, wilson_ci, z_critical
from .trend import detect_change_points, moving_average, period_over_period, summarize
from .validation import (
    CheckResult,
    ValidationResult,
    validate_analysis,
)

__all__ = [
    "anomaly_summary",
    "ewma_control_chart",
    "flag_anomalies",
    "robust_zscore",
    "amount_contribution",
    "decompose_by_customer_group",
    "decompose_rate_change",
    "industry_risk_premium",
    "top_risk_customers",
    "concentration_summary",
    "cr_n",
    "hhi",
    "level",
    "build_insights",
    "aggregate_expected_loss",
    "compute_expected_loss",
    "relative_change",
    "wilson_ci",
    "z_critical",
    "detect_change_points",
    "moving_average",
    "period_over_period",
    "summarize",
    "CheckResult",
    "ValidationResult",
    "validate_analysis",
]
