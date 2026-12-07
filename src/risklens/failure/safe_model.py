"""安全模型制品：版本化、非执行型，禁止反序列化。

背景
----
旧模型包把训练好的 sklearn 对象 pickle 后塞进 JSON，加载时 ``pickle.loads``
即可执行任意代码。只要模型文件来自不可信来源（下载、缓存、共享目录），
这就是任意代码执行边界。

本模块定义**纯数据**制品格式：只允许 JSON 基础类型，加载端逐字段校验
（版本、类型白名单、特征顺序、数值有限性、结构上限），并用纯 Python
实现推理。制品内容永远不经过 ``eval`` / ``exec`` / ``pickle`` / 动态导入。

支持的模型类型（白名单）
------------------------
``logistic_regression``
    标准化 + 二分类逻辑回归，导出 ``mean/scale/coef/intercept``。
``tree_ensemble``
    LightGBM 二分类 GBDT，导出每棵树的 ``split_feature/threshold/left/right/leaf``。
    缺省值分支（NaN）不参与：RiskLens 的特征矩阵在编码阶段已填 0，不做缺失值
    路由；若训练时出现 NaN，导出阶段的等价性自检会拒绝该模型。

其他模型类型在导出时明确拒绝，不保留 pickle 兼容路径。
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = 1
SUPPORTED_MODEL_TYPES: tuple[str, ...] = ("logistic_regression", "tree_ensemble")

#: 制品文件大小上限（字节）
MAX_ARTIFACT_BYTES: int = 8 * 1024 * 1024
#: 树数量上限
MAX_TREE_COUNT: int = 4000
#: 单棵树节点上限
MAX_NODES_PER_TREE: int = 5000
#: 节点总数上限
MAX_TOTAL_NODES: int = 200_000
#: 树深上限
MAX_TREE_DEPTH: int = 64
#: 导出自检的最大允许概率偏差
EXPORT_TOLERANCE: float = 1e-6


class ModelArtifactError(RuntimeError):
    """模型制品加载/校验失败（不可重试）。"""

    code = "invalid_model_artifact"

    def __init__(self, message: str, *, code: str | None = None):
        self.code = code or type(self).code
        super().__init__(message)


class ModelArtifactFormatError(ModelArtifactError):
    code = "invalid_model_artifact_format"


class UnsupportedModelTypeError(ModelArtifactError):
    code = "unsupported_model_type"


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require(condition: bool, message: str, *, code: str | None = None) -> None:
    if not condition:
        raise ModelArtifactFormatError(message, code=code)


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------
def _linear_params(model: Any) -> dict:
    steps = getattr(model, "named_steps", None)
    if not isinstance(steps, Mapping):
        raise UnsupportedModelTypeError("仅支持 StandardScaler + LogisticRegression 管线")
    scaler = steps.get("scale")
    clf = steps.get("clf")
    if scaler is None or clf is None:
        raise UnsupportedModelTypeError("线性模型必须是 scale + clf 两步管线")
    if not all(hasattr(clf, name) for name in ("coef_", "intercept_")):
        raise UnsupportedModelTypeError("分类器缺少 coef_/intercept_")
    coef = np.asarray(clf.coef_, dtype=float)
    intercept = np.asarray(clf.intercept_, dtype=float).ravel()
    if coef.ndim != 2 or coef.shape[0] != 1:
        raise UnsupportedModelTypeError("仅支持二分类逻辑回归")
    mean = np.asarray(scaler.mean_, dtype=float).ravel()
    scale = np.asarray(scaler.scale_, dtype=float).ravel()
    if not (coef.shape[1] == mean.size == scale.size):
        raise ModelArtifactFormatError("系数、均值与缩放长度不一致")
    for array in (coef, mean, scale, intercept):
        if not np.all(np.isfinite(array)):
            raise ModelArtifactFormatError("线性模型参数包含非有限数值")
    if np.any(scale == 0):
        raise ModelArtifactFormatError("标准化缩放因子不能为 0")
    return {
        "mean": [float(v) for v in mean],
        "scale": [float(v) for v in scale],
        "coef": [float(v) for v in coef[0]],
        "intercept": float(intercept[0]),
    }


def _tree_params(model: Any) -> dict:
    if type(model).__name__ != "LGBMClassifier":
        raise UnsupportedModelTypeError("tree_ensemble 仅支持 LightGBM LGBMClassifier")
    classes = [int(c) for c in getattr(model, "classes_", [])]
    if classes != [0, 1]:
        raise UnsupportedModelTypeError("仅支持二分类 LightGBM 模型")
    booster = model.booster_
    dumped = booster.dump_model()
    objective = dumped.get("objective")
    if not isinstance(objective, str) or not objective.startswith("binary"):
        raise UnsupportedModelTypeError(f"仅支持二分类目标函数，实际为 {objective!r}")
    tree_info = dumped.get("tree_info") or []
    if not tree_info:
        raise ModelArtifactFormatError("模型不包含任何树")
    if len(tree_info) > MAX_TREE_COUNT:
        raise ModelArtifactFormatError(f"树数量 {len(tree_info)} 超过上限 {MAX_TREE_COUNT}")

    total_nodes = 0

    def convert(node: Mapping, depth: int) -> dict:
        nonlocal total_nodes
        if depth > MAX_TREE_DEPTH:
            raise ModelArtifactFormatError("树深超过上限")
        total_nodes += 1
        if total_nodes > MAX_TOTAL_NODES:
            raise ModelArtifactFormatError("节点总数超过上限")
        if "leaf_value" in node and "split_feature" not in node:
            value = node["leaf_value"]
            if not _is_finite_number(value):
                raise ModelArtifactFormatError("叶子节点数值非法")
            return {"v": float(value)}
        if "split_feature" not in node:
            raise ModelArtifactFormatError("节点结构非法：既非叶子也无分裂特征")
        if node.get("decision_type") not in ("<=", 2):
            raise ModelArtifactFormatError(
                f"不支持的决策类型 {node.get('decision_type')!r}"
            )
        feature = node["split_feature"]
        threshold = node["threshold"]
        if not isinstance(feature, int) or feature < 0:
            raise ModelArtifactFormatError("分裂特征索引非法")
        if not _is_finite_number(threshold):
            raise ModelArtifactFormatError("分裂阈值非法")
        left = node.get("left_child")
        right = node.get("right_child")
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            raise ModelArtifactFormatError("内部节点缺少子节点")
        return {
            "f": int(feature),
            "t": float(threshold),
            "l": convert(left, depth + 1),
            "r": convert(right, depth + 1),
        }

    trees = [convert(item["tree_structure"], 1) for item in tree_info]
    return {"trees": trees}


def export_artifact(model: Any, encoder: Any) -> dict:
    """把训练好的模型导出为安全制品（纯数据）。"""
    name = type(model).__name__
    if name == "Pipeline":
        model_type = "logistic_regression"
        parameters = _linear_params(model)
    elif name == "LGBMClassifier":
        model_type = "tree_ensemble"
        parameters = _tree_params(model)
    elif hasattr(model, "predict_proba") and callable(model.predict_proba):
        raise UnsupportedModelTypeError(
            f"模型类型 {name} 暂不支持安全导出；"
            "请使用 logistic_regression 或 tree_ensemble（LightGBM）"
        )
    else:
        raise UnsupportedModelTypeError(f"对象 {name} 不是可导出的分类模型")

    feature_order = list(encoder.feature_order)
    _require(len(feature_order) > 0, "特征列表为空", code="invalid_model_artifact_format")
    # 特征索引必须落在特征向量范围内
    if model_type == "tree_ensemble":
        max_index = max(_max_feature(tree) for tree in parameters["trees"])
        _require(
            0 <= max_index < len(feature_order),
            f"分裂特征索引 {max_index} 超出特征数量 {len(feature_order)}",
            code="invalid_model_artifact_format",
        )
    else:
        _require(
            len(parameters["coef"]) == len(feature_order),
            "线性模型系数数量与特征数量不一致",
            code="invalid_model_artifact_format",
        )

    return {
        "format_version": FORMAT_VERSION,
        "model_type": model_type,
        "feature_names": feature_order,
        "feature_order": feature_order,
        "numeric": list(encoder.numeric),
        "categorical": list(encoder.categorical),
        "categories": {k: list(v) for k, v in encoder.categories.items()},
        "model_parameters": parameters,
        "metadata": {
            "target": "",
            "trained_with": name,
            "note": "非执行型制品；加载端逐字段校验，不使用 pickle",
        },
    }


def _max_feature(node: Mapping) -> int:
    if "f" not in node:
        return -1
    return max(int(node["f"]), _max_feature(node["l"]), _max_feature(node["r"]))


# ---------------------------------------------------------------------------
# 推理
# ---------------------------------------------------------------------------
class SafeProbabilityModel:
    """纯 Python 推理；接口与 sklearn ``predict_proba`` 对齐。"""

    def __init__(self, model_type: str, parameters: Mapping, feature_count: int):
        self.model_type = model_type
        self.feature_count = feature_count
        if model_type == "logistic_regression":
            self._mean = np.asarray(parameters["mean"], dtype=float)
            self._scale = np.asarray(parameters["scale"], dtype=float)
            self._coef = np.asarray(parameters["coef"], dtype=float)
            self._intercept = float(parameters["intercept"])
        elif model_type == "tree_ensemble":
            self._trees = parameters["trees"]
        else:  # pragma: no cover - 由白名单保证
            raise UnsupportedModelTypeError(f"未知模型类型：{model_type}")

    # ------------------------------------------------------------------
    def _matrix(self, matrix: Any) -> np.ndarray:
        if hasattr(matrix, "to_numpy"):
            array = matrix.to_numpy(dtype=float)
        else:
            array = np.asarray(matrix, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[1] != self.feature_count:
            raise ModelArtifactFormatError(
                f"特征数量不匹配：模型需要 {self.feature_count}，实际 {array.shape[1]}"
            )
        return array

    def predict_proba(self, matrix: Any) -> np.ndarray:
        array = self._matrix(matrix)
        if self.model_type == "logistic_regression":
            logits = ((array - self._mean) / self._scale) @ self._coef + self._intercept
            positive = 1.0 / (1.0 + np.exp(-logits))
        else:
            counts = np.zeros(array.shape[0], dtype=float)
            for tree in self._trees:
                counts += np.array([_tree_value(tree, row) for row in array])
            positive = 1.0 / (1.0 + np.exp(-counts))
        return np.column_stack([1.0 - positive, positive])


def _tree_value(node: Mapping, row: np.ndarray) -> float:
    while "f" in node:
        node = node["l"] if row[node["f"]] <= node["t"] else node["r"]
    return float(node["v"])


# ---------------------------------------------------------------------------
# 加载与校验
# ---------------------------------------------------------------------------
@dataclass
class ModelArtifact:
    model_type: str
    model: SafeProbabilityModel
    encoder: Any
    threshold: float
    feature_order: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    path: str = ""

    def predict_proba(self, matrix: Any) -> np.ndarray:  # 便利代理
        return self.model.predict_proba(matrix)


def _validate_encoder_block(payload: Mapping) -> tuple[list[str], list[str], list[str], dict]:
    numeric = payload.get("numeric")
    categorical = payload.get("categorical")
    categories = payload.get("categories") or {}
    feature_order = payload.get("feature_order")
    for name, value in (
        ("numeric", numeric),
        ("categorical", categorical),
        ("feature_order", feature_order),
    ):
        _require(
            isinstance(value, list) and all(isinstance(item, str) for item in value),
            f"{name} 必须是字符串列表",
            code="invalid_model_artifact_format",
        )
    _require(
        all(isinstance(item, str) for item in numeric),
        "numeric 必须是字符串列表",
        code="invalid_model_artifact_format",
    )
    _require(
        isinstance(categories, Mapping),
        "categories 必须是映射",
        code="invalid_model_artifact_format",
    )
    normalized: dict[str, list[str]] = {}
    for key, values in categories.items():
        _require(isinstance(key, str), "categories 的键必须是字符串")
        _require(
            isinstance(values, list) and all(isinstance(item, str) for item in values),
            f"categories[{key}] 必须是字符串列表",
            code="invalid_model_artifact_format",
        )
        normalized[key] = list(values)
    expected = list(numeric)
    for name in categorical:
        for value in normalized.get(name, []):
            expected.append(f"{name}={value}")
    _require(
        list(feature_order) == expected,
        "feature_order 与 numeric/categorical/categories 推得的顺序不一致",
        code="invalid_model_artifact_format",
    )
    _require(len(feature_order) > 0, "特征列表为空", code="invalid_model_artifact_format")
    _require(
        len(set(feature_order)) == len(feature_order),
        "特征名重复",
        code="invalid_model_artifact_format",
    )
    return list(numeric), list(categorical), expected, normalized


def _validate_linear(params: Mapping, feature_count: int) -> dict:
    result = {}
    for key in ("mean", "scale", "coef"):
        values = params.get(key)
        _require(
            isinstance(values, list) and len(values) == feature_count,
            f"{key} 长度必须等于特征数 {feature_count}",
            code="invalid_model_artifact_format",
        )
        _require(
            all(_is_finite_number(v) for v in values),
            f"{key} 包含非有限数值",
            code="invalid_model_artifact_format",
        )
        result[key] = [float(v) for v in values]
    _require(
        all(v != 0 for v in result["scale"]),
        "scale 不能为 0",
        code="invalid_model_artifact_format",
    )
    intercept = params.get("intercept")
    _require(
        _is_finite_number(intercept),
        "intercept 必须是有限数值",
        code="invalid_model_artifact_format",
    )
    result["intercept"] = float(intercept)
    return result


def _count_nodes(node: Mapping, depth: int = 1) -> tuple[int, int]:
    if depth > MAX_TREE_DEPTH:
        raise ModelArtifactFormatError("树深超过上限")
    if "f" not in node:
        _require("v" in node, "叶子节点缺少数值", code="invalid_model_artifact_format")
        return 1, depth
    total = 1
    max_depth = depth
    for side in ("l", "r"):
        child = node.get(side)
        _require(isinstance(child, Mapping), "内部节点缺少子节点", code="invalid_model_artifact_format")
        subtotal, subdepth = _count_nodes(child, depth + 1)
        total += subtotal
        max_depth = max(max_depth, subdepth)
    return total, max_depth


def _validate_trees(params: Mapping, feature_count: int) -> dict:
    trees = params.get("trees")
    _require(isinstance(trees, list) and trees, "trees 必须是非空列表", code="invalid_model_artifact_format")
    _require(len(trees) <= MAX_TREE_COUNT, "树数量超过上限", code="invalid_model_artifact_format")
    total_nodes = 0
    validated: list[dict] = []

    def check(node: Mapping) -> dict:
        nonlocal total_nodes
        if "f" not in node:
            value = node.get("v")
            _require(
                _is_finite_number(value),
                "叶子节点数值非法",
                code="invalid_model_artifact_format",
            )
            return {"v": float(value)}
        feature = node.get("f")
        threshold = node.get("t")
        _require(
            isinstance(feature, int) and 0 <= feature < feature_count,
            "分裂特征索引越界",
            code="invalid_model_artifact_format",
        )
        _require(
            _is_finite_number(threshold),
            "分裂阈值非法",
            code="invalid_model_artifact_format",
        )
        left = node.get("l")
        right = node.get("r")
        _require(
            isinstance(left, Mapping) and isinstance(right, Mapping),
            "内部节点缺少子节点",
            code="invalid_model_artifact_format",
        )
        return {
            "f": int(feature),
            "t": float(threshold),
            "l": check(left),
            "r": check(right),
        }

    for tree in trees:
        _require(isinstance(tree, Mapping), "树必须是对象", code="invalid_model_artifact_format")
        validated.append(check(tree))
        nodes, _ = _count_nodes(validated[-1])
        total_nodes += nodes
        _require(
            nodes <= MAX_NODES_PER_TREE, "单棵树的节点数超过上限", code="invalid_model_artifact_format"
        )
        _require(
            total_nodes <= MAX_TOTAL_NODES, "节点总数超过上限", code="invalid_model_artifact_format"
        )
    return {"trees": validated}


def load_artifact(path: Path | str) -> ModelArtifact:
    """加载并校验安全制品。任何不合法输入都抛出 :class:`ModelArtifactError`。"""
    path = Path(path)
    if not path.is_file():
        raise ModelArtifactFormatError(f"模型制品不存在：{path}", code="model_artifact_missing")
    size = path.stat().st_size
    if size > MAX_ARTIFACT_BYTES:
        raise ModelArtifactFormatError(
            f"模型制品过大：{size} 字节 > 上限 {MAX_ARTIFACT_BYTES}",
            code="model_artifact_too_large",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelArtifactFormatError(
            f"模型制品不是合法 JSON：{exc}", code="invalid_model_artifact_format"
        ) from exc
    if not isinstance(payload, Mapping):
        raise ModelArtifactFormatError("模型制品必须是 JSON 对象")

    version = payload.get("format_version")
    if version != FORMAT_VERSION:
        raise ModelArtifactFormatError(
            f"不支持的模型制品版本 {version!r}（只支持 {FORMAT_VERSION}，"
            "旧 pickle 格式不被接受）",
            code="unsupported_model_artifact_version",
        )
    model_type = payload.get("model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise UnsupportedModelTypeError(
            f"不支持的模型类型 {model_type!r}；允许：{list(SUPPORTED_MODEL_TYPES)}",
            code="unsupported_model_type",
        )
    if "model_b64" in payload:
        raise ModelArtifactFormatError(
            "检测到旧版内嵌序列化模型（model_b64），拒绝加载",
            code="legacy_model_artifact_rejected",
        )

    numeric, categorical, feature_order, categories = _validate_encoder_block(payload)
    params = payload.get("model_parameters")
    _require(isinstance(params, Mapping), "model_parameters 必须是对象")
    if model_type == "logistic_regression":
        parameters = _validate_linear(params, len(feature_order))
    else:
        parameters = _validate_trees(params, len(feature_order))

    threshold = payload.get("threshold", 0.5)
    _require(
        _is_finite_number(threshold) and 0.0 <= float(threshold) <= 1.0,
        "threshold 必须是 [0,1] 内的有限数值",
        code="invalid_model_artifact_format",
    )

    from ..failure.modeling import FeatureEncoder

    encoder = FeatureEncoder(numeric, categorical, categories)
    _require(
        list(encoder.feature_order) == feature_order,
        "特征编码器重建顺序与制品不一致",
        code="invalid_model_artifact_format",
    )
    metadata = payload.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    model = SafeProbabilityModel(model_type, parameters, len(feature_order))
    return ModelArtifact(
        model_type=model_type,
        model=model,
        encoder=encoder,
        threshold=float(threshold),
        feature_order=feature_order,
        metadata=dict(metadata),
        path=str(path),
    )


def verify_equivalence(
    artifact: ModelArtifact,
    original: Any,
    sample_matrix: Any,
) -> float:
    """对比安全推理与原始模型在样本上的预测，返回最大绝对偏差。"""
    if sample_matrix is None:
        return 0.0
    expected = np.asarray(original.predict_proba(sample_matrix), dtype=float)[:, 1]
    actual = np.asarray(artifact.model.predict_proba(sample_matrix), dtype=float)[:, 1]
    if expected.shape != actual.shape:
        raise ModelArtifactFormatError("导出自检失败：预测形状不一致")
    deviation = float(np.max(np.abs(expected - actual))) if expected.size else 0.0
    if not math.isfinite(deviation) or deviation > EXPORT_TOLERANCE:
        raise ModelArtifactFormatError(
            f"导出自检失败：安全推理与原始模型偏差 {deviation:.6g} 超过 {EXPORT_TOLERANCE}"
        )
    return deviation


def iter_numbers(value: Any) -> Iterable[Any]:  # 供测试/调试使用
    if isinstance(value, Mapping):
        for item in value.values():
            yield from iter_numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_numbers(item)
    else:
        yield value
