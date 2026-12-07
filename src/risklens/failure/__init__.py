"""失败预测与风险感知干预。

本模块实现研究方案 4.1 ~ 4.5：

- 4.1 数据采集与 Trace 结构：统一的「任务执行记录」（agent_task_runs + 扩展的 agent_steps）；
- 4.2 特征工程：任务 / 数据库 / 执行 / Agent 四类特征 + 复杂度评分；
- 4.3 标签设计：首次执行失败、最终任务失败、结果质量不合格三个互不等价的标签；
- 4.4 模型训练：LR / RF / XGBoost / LightGBM + PR-AUC / 校准评估；
- 4.5 动态干预：风险感知执行（预测 -> 分级校验 -> 干预效果评估）。

设计红线（对应 4.1 的注意事项）：
预测特征必须在「决策时点」可观测。执行耗时、错误类型、返回行数等事后结果
只进入观察记录与标签，绝不进入预测特征矩阵。
"""
from .faults import (
    FAULT_CLASSES,
    PARAM_LEVEL_FAULTS,
    FaultInjector,
    FaultPlan,
    ParamLevelInjector,
)
from .features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURES,
    NUMERIC_FEATURES,
    WALL_CLOCK_FEATURES,
    RiskContext,
    build_features,
    schema_complexity,
)
from .intervention import (
    EnhancedValidator,
    ModelRiskGate,
    RiskDecision,
    RiskGate,
    RuleRiskGate,
)
from .labels import (
    LABEL_COLUMNS,
    TaskLabels,
    build_task_labels,
    step_labels,
)
from .preview import planned_sql, planned_sql_plan, sql_structure

__all__ = [
    "CATEGORICAL_FEATURES",
    "FAULT_CLASSES",
    "FEATURE_COLUMNS",
    "FORBIDDEN_FEATURES",
    "LABEL_COLUMNS",
    "NUMERIC_FEATURES",
    "PARAM_LEVEL_FAULTS",
    "WALL_CLOCK_FEATURES",
    "EnhancedValidator",
    "FaultInjector",
    "FaultPlan",
    "ModelRiskGate",
    "ParamLevelInjector",
    "RiskContext",
    "RiskDecision",
    "RiskGate",
    "RuleRiskGate",
    "TaskLabels",
    "build_features",
    "build_task_labels",
    "planned_sql",
    "planned_sql_plan",
    "schema_complexity",
    "sql_structure",
    "step_labels",
]
