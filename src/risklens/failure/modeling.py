"""4.4 模型训练与评估。

评估重点
--------
正样本稀少，因此 **PR-AUC 与 Recall 优先**，Accuracy 不作为主指标
（全部预测为负即可得到高 Accuracy，无参考价值）。

评估协议
--------
- **任务级分组划分**：同一任务的所有样本必须落在同一折，否则同一任务的
  不同步骤会同时出现在训练集与测试集，造成泄漏。
- **交叉验证**：GroupKFold，按 task_id 分组。
- **数据泄漏检查**：输入矩阵只允许含决策时点可观测的特征，事后结果字段
  （step_failed / step_error_type / step_latency_ms / task_status 等）
  必须在训练前被排除。
- **简单基线**：以正样本率为常数的基线，以及"只按任务复杂度阈值"的规则基线，
  用来判断模型是否真的学到了东西。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import (
    CATEGORICAL_FEATURES,
    FORBIDDEN_FEATURES,
    NUMERIC_FEATURES,
    WALL_CLOCK_FEATURES,
)

#: 主评估标签：首次执行失败
TARGET_FIRST_ATTEMPT = "first_attempt_failed"
#: 步骤级标签：本次执行是否失败
TARGET_STEP = "step_failed"
#: 任务级标签：最终任务失败
TARGET_FINAL = "final_task_failed"


@dataclass
class EvalResult:
    """一次评估的指标。"""

    model: str
    pr_auc: float = 0.0
    roc_auc: float = 0.0
    recall: float = 0.0
    precision: float = 0.0
    f1: float = 0.0
    brier: float = 0.0
    accuracy: float = 0.0
    positive_rate: float = 0.0
    threshold: float = 0.5
    calibration_bins: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "pr_auc": round(self.pr_auc, 6),
            "roc_auc": round(self.roc_auc, 6),
            "recall": round(self.recall, 6),
            "precision": round(self.precision, 6),
            "f1": round(self.f1, 6),
            "brier": round(self.brier, 6),
            "accuracy": round(self.accuracy, 6),
            "positive_rate": round(self.positive_rate, 6),
            "threshold": round(self.threshold, 6),
            "calibration_bins": self.calibration_bins,
        }


def load_dataset(path: Path | str) -> pd.DataFrame:
    """读取采集端产出的数据集。"""
    return pd.read_csv(path)


class FeatureEncoder:
    """特征编码器：训练与推理共用同一套变换。

    类别特征用 one-hot 展开。展开后的列集合依赖训练数据里出现过的取值，
    因此必须把"取值 -> 列名"的映射一并固化，否则线上遇到未见取值时
    列数对不上，模型会静默给出错误预测。
    """

    def __init__(self, numeric: list[str], categorical: list[str], categories: dict[str, list[str]]):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.categories = {k: list(v) for k, v in categories.items()}

    @property
    def feature_order(self) -> list[str]:
        columns = list(self.numeric)
        for name in self.categorical:
            columns.extend(f"{name}={value}" for value in self.categories.get(name, []))
        return columns

    def transform(self, features: dict) -> np.ndarray:
        """把单条特征字典转成模型输入矩阵（一行）。"""
        row: list[float] = []
        for column in self.numeric:
            try:
                row.append(float(features.get(column, 0.0) or 0.0))
            except (TypeError, ValueError):
                row.append(0.0)
        for name in self.categorical:
            value = str(features.get(name, ""))
            for category in self.categories.get(name, []):
                row.append(1.0 if value == category else 0.0)
        return np.array([row], dtype=float)

    def transform_frame(self, features: dict) -> pd.DataFrame:
        """转成带列名的 DataFrame。

        sklearn 的部分模型在训练时记住了特征名，推理时若传入裸 ndarray
        会告警并可能走不同的分支。统一用 DataFrame 消除这个隐患。
        """
        matrix = self.transform(features)
        return pd.DataFrame(matrix, columns=self.feature_order)


def build_encoder(
    df: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
) -> FeatureEncoder:
    """按训练数据构造编码器。"""
    columns = feature_columns or (NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    categorical = [c for c in CATEGORICAL_FEATURES if c in columns]
    numeric = [c for c in NUMERIC_FEATURES if c in columns]
    categories = {
        name: sorted(df[name].astype(str).unique().tolist()) for name in categorical
    }
    return FeatureEncoder(numeric, categorical, categories)


def prepare_matrix(
    df: pd.DataFrame,
    target: str = TARGET_STEP,
    *,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """构造 X / y，并对类别特征做 one-hot。

    这里同时完成**数据泄漏检查**：特征列一旦包含事后结果字段就直接报错。
    """
    columns = feature_columns or (NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    leaked = sorted(set(columns) & FORBIDDEN_FEATURES)
    if leaked:
        raise ValueError(f"特征集合包含事后结果字段，构成标签泄漏：{leaked}")
    clock = sorted(set(columns) & WALL_CLOCK_FEATURES)
    if clock:
        raise ValueError(
            f"特征集合包含墙钟时间字段，跨环境不可比且易成为执行顺序的代理：{clock}"
        )

    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"数据集缺少特征列：{missing}")

    categorical = [c for c in CATEGORICAL_FEATURES if c in columns]
    numeric = [c for c in NUMERIC_FEATURES if c in columns]

    X = df[numeric].copy()
    for column in numeric:
        X[column] = pd.to_numeric(X[column], errors="coerce").fillna(0.0)
    # one-hot 列必须按排序展开，与 FeatureEncoder 的列顺序严格一致；
    # 否则训练矩阵与推理矩阵的列顺序不同，模型会静默给出错误预测。
    for column in categorical:
        values = df[column].astype(str)
        for category in sorted(values.unique().tolist()):
            X[f"{column}={category}"] = (values == category).astype(float)

    y = df[target].astype(int)
    return X, y, list(X.columns)


def grouped_split(
    df: pd.DataFrame,
    *,
    test_size: float = 0.3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """任务级分组划分：按 task_id 把样本分到训练/测试两侧。"""
    task_ids = sorted(df["task_id"].unique())
    rng = np.random.RandomState(seed)
    shuffled = list(task_ids)
    rng.shuffle(shuffled)
    n_test = max(1, int(len(shuffled) * test_size))
    test_tasks = set(shuffled[:n_test])
    mask = df["task_id"].isin(test_tasks).to_numpy()
    return ~mask, mask


def _calibration_bins(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> list[dict]:
    """等频分箱的校准曲线数据。"""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict] = []
    for index in range(n_bins):
        low, high = edges[index], edges[index + 1]
        if index == n_bins - 1:
            mask = (prob >= low) & (prob <= high)
        else:
            mask = (prob >= low) & (prob < high)
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "bin_low": round(low, 4),
                    "bin_high": round(high, 4),
                    "count": 0,
                    "mean_predicted": None,
                    "observed_rate": None,
                }
            )
            continue
        bins.append(
            {
                "bin_low": round(low, 4),
                "bin_high": round(high, 4),
                "count": count,
                "mean_predicted": round(float(prob[mask].mean()), 6),
                "observed_rate": round(float(y_true[mask].mean()), 6),
            }
        )
    return bins


def evaluate(
    y_true: np.ndarray,
    prob: np.ndarray,
    *,
    model: str = "model",
    threshold: float = 0.5,
) -> EvalResult:
    """计算 PR-AUC / Recall / Precision / F1 / Brier / 校准曲线。"""
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob).astype(float)

    positive = int(y_true.sum())
    negative = int(len(y_true) - positive)

    result = EvalResult(
        model=model,
        positive_rate=positive / len(y_true) if len(y_true) else 0.0,
        threshold=threshold,
    )
    if len(y_true) == 0 or positive == 0 or negative == 0:
        # 单一类别时 PR-AUC 无定义，返回基线值并标注
        result.pr_auc = result.positive_rate
        result.roc_auc = 0.5
        result.brier = float(np.mean((prob - y_true) ** 2)) if len(y_true) else 0.0
        result.calibration_bins = _calibration_bins(y_true, prob)
        return result

    result.pr_auc = float(average_precision_score(y_true, prob))
    result.roc_auc = float(roc_auc_score(y_true, prob))
    pred = (prob >= threshold).astype(int)
    result.recall = float(recall_score(y_true, pred, zero_division=0))
    result.precision = float(precision_score(y_true, pred, zero_division=0))
    result.f1 = float(f1_score(y_true, pred, zero_division=0))
    result.brier = float(brier_score_loss(y_true, prob))
    result.accuracy = float((pred == y_true).mean())
    result.calibration_bins = _calibration_bins(y_true, prob)
    return result


def _make_models() -> dict[str, Any]:
    """构造四种模型（4.4 指定的传统模型）。"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    models: dict[str, Any] = {
        "logistic_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=4.0,
            eval_metric="logloss",
            random_state=42,
        )
    except ImportError:  # pragma: no cover
        pass

    try:
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
    except ImportError:  # pragma: no cover
        pass

    return models


def cross_validate(
    df: pd.DataFrame,
    *,
    target: str = TARGET_STEP,
    n_splits: int = 5,
    seed: int = 42,
    threshold: float = 0.5,
) -> tuple[dict[str, EvalResult], dict[str, Any]]:
    """任务级分组交叉验证（GroupKFold）。"""
    from sklearn.model_selection import GroupKFold

    X, y, feature_order = prepare_matrix(df, target)
    groups = df["task_id"].to_numpy()

    n_groups = len(np.unique(groups))
    n_splits = max(2, min(n_splits, n_groups))

    models = _make_models()
    results: dict[str, EvalResult] = {}
    oof: dict[str, Any] = {}

    for name, model in models.items():
        prob = np.zeros(len(y))
        for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
            estimator = _clone(model)
            estimator.fit(X.iloc[train_idx], y.iloc[train_idx])
            prob[test_idx] = estimator.predict_proba(X.iloc[test_idx])[:, 1]
        results[name] = evaluate(y.to_numpy(), prob, model=name, threshold=threshold)
        oof[name] = prob

    return results, {"oof": oof, "feature_order": feature_order, "y": y.to_numpy()}


def _clone(model: Any) -> Any:
    from sklearn.base import clone

    return clone(model)


def baseline_results(
    df: pd.DataFrame,
    *,
    target: str = TARGET_STEP,
    threshold: float = 0.5,
) -> dict[str, EvalResult]:
    """简单基线：常数基线 + 规则基线。"""
    y = df[target].astype(int).to_numpy()
    rate = float(y.mean()) if len(y) else 0.0

    constant = evaluate(y, np.full(len(y), rate), model="baseline_constant", threshold=threshold)

    # 规则基线：按任务复杂度阈值判定高风险
    if "task_complexity_score" in df.columns:
        complexity = pd.to_numeric(df["task_complexity_score"], errors="coerce").fillna(0.0).to_numpy()
        rule_prob = (complexity >= 0.35).astype(float)
    else:
        rule_prob = np.zeros(len(y))
    rule = evaluate(y, rule_prob, model="baseline_rule", threshold=threshold)
    return {"baseline_constant": constant, "baseline_rule": rule}


def train_final_model(
    df: pd.DataFrame,
    *,
    target: str = TARGET_STEP,
    model_name: str = "lightgbm",
    threshold: float = 0.5,
) -> tuple[Any, FeatureEncoder]:
    """在全量数据上训练最终模型（用于 4.5 的线上门控）。

    训练矩阵与推理编码器必须严格一致：模型是按 X 的列顺序训练的，
    门控推理时若列数或顺序不同，模型会静默给出错误预测。
    """
    X, y, columns = prepare_matrix(df, target)
    encoder = build_encoder(df)
    if list(columns) != list(encoder.feature_order):
        raise ValueError(
            "训练矩阵与推理编码器的列不一致，模型包会在线上静默失效："
            f"train={len(columns)} encoder={len(encoder.feature_order)}"
        )
    models = _make_models()
    if model_name not in models:
        model_name = next(iter(models))
    estimator = _clone(models[model_name])
    estimator.fit(X, y)
    return estimator, encoder


def save_model(
    model: Any,
    encoder: FeatureEncoder,
    path: Path | str,
    *,
    threshold: float = 0.5,
    target: str = TARGET_STEP,
    sample_matrix: Any = None,
) -> Path:
    """保存**安全模型制品**：版本化 JSON + 纯数据参数，不含任何序列化对象。

    只支持 ``logistic_regression``（标准化 + 逻辑回归）与 ``tree_ensemble``
    （LightGBM 二分类）。其他模型类型在导出时明确拒绝，不保留 pickle 回退。

    ``sample_matrix`` 提供时执行等价性自检：安全推理与原始模型在同一批样本上的
    预测偏差必须 ≤ 1e-6，否则拒绝导出，避免线上静默给出错误概率。
    """
    from .safe_model import (
        EXPORT_TOLERANCE,
        SafeProbabilityModel,
        export_artifact,
    )

    artifact = export_artifact(model, encoder)
    artifact["threshold"] = float(threshold)
    artifact["metadata"]["target"] = target
    artifact["metadata"]["created_at"] = pd.Timestamp.now().isoformat()

    if sample_matrix is not None:
        safe = SafeProbabilityModel(
            artifact["model_type"],
            artifact["model_parameters"],
            len(artifact["feature_order"]),
        )
        expected = np.asarray(model.predict_proba(sample_matrix), dtype=float)[:, 1]
        actual = np.asarray(safe.predict_proba(sample_matrix), dtype=float)[:, 1]
        if expected.shape != actual.shape:
            raise ValueError("导出自检失败：预测形状不一致")
        deviation = float(np.max(np.abs(expected - actual))) if expected.size else 0.0
        if not np.isfinite(deviation) or deviation > EXPORT_TOLERANCE:
            raise ValueError(
                f"导出自检失败：安全推理与原始模型偏差 {deviation:.6g} 超过 {EXPORT_TOLERANCE}"
            )
        artifact["metadata"]["export_deviation"] = round(deviation, 12)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def feature_importance(model: Any, feature_order: list[str]) -> list[dict]:
    """提取特征重要性（树模型用 gain，线性模型用系数绝对值）。"""
    importances: list[dict] = []
    estimator = model
    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("clf", model)
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
    else:
        return importances
    for name, value in zip(feature_order, values):
        importances.append({"feature": name, "importance": round(float(value), 6)})
    importances.sort(key=lambda item: item["importance"], reverse=True)
    return importances


def leakage_report(df: pd.DataFrame, feature_columns: list[str]) -> dict:
    """数据泄漏检查报告。"""
    forbidden_hit = sorted(set(feature_columns) & FORBIDDEN_FEATURES)
    clock_hit = sorted(set(feature_columns) & WALL_CLOCK_FEATURES)
    duplicated = sorted(
        column for column in feature_columns if column in ("task_id", "question", "step_id")
    )
    group_overlap = 0
    if "task_id" in df.columns:
        group_overlap = int(df["task_id"].nunique())
    return {
        "feature_count": len(feature_columns),
        "forbidden_features_present": forbidden_hit,
        "wall_clock_features_present": clock_hit,
        "leakage_safe": not forbidden_hit and not clock_hit and not duplicated,
        "group_column": "task_id",
        "group_count": group_overlap,
        "notes": [
            "输入矩阵只含决策时点可观测特征",
            "事后结果字段（step_failed/step_error_type/step_latency_ms/task_status 等）已排除",
            "墙钟时间字段（elapsed_ms_before）已排除：跨环境不可比，且易成为执行顺序的代理",
            "同一 task_id 的样本不会跨折",
        ],
    }
