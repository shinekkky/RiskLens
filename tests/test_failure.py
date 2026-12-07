"""失败预测与风险干预模块的测试。

覆盖：
- 特征装配：决策时点约束、墙钟特征排除、Schema 复杂度；
- SQL 预览：结构解析、参数绑定一致性；
- 标签：三个标签的语义差异与边界情况；
- 故障注入：确定性、属性驱动；
- 增强校验：检出与修复能力；
- 建模：数据泄漏检查、任务级分组划分、指标计算；
- 门控：模型加载、阈值行为、降级路径。
"""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from risklens.failure.faults import FaultInjector
from risklens.failure.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    WALL_CLOCK_FEATURES,
    PriorStep,
    RiskContext,
    assert_no_leakage,
    build_features,
    schema_complexity,
)
from risklens.failure.intervention import (
    ACTION_ENHANCED,
    ACTION_NORMAL,
    EnhancedValidator,
    ModelRiskGate,
    RuleRiskGate,
)
from risklens.failure.labels import (
    build_task_labels,
    step_labels,
)
from risklens.failure.modeling import (
    grouped_split,
    leakage_report,
    prepare_matrix,
)
from risklens.failure.preview import planned_sql_plan, sql_structure
from risklens.tracing import TraceRecorder


class TestSchemaComplexity(unittest.TestCase):
    def test_static_features(self) -> None:
        schema = schema_complexity()
        self.assertGreater(schema["schema_table_count"], 0)
        self.assertGreater(schema["schema_column_count"], 0)
        self.assertGreater(schema["schema_view_count"], 0)
        self.assertGreaterEqual(schema["schema_complexity"], 0.0)
        self.assertLessEqual(schema["schema_complexity"], 1.0)

    def test_deterministic(self) -> None:
        self.assertEqual(schema_complexity(), schema_complexity())


class TestSqlPreview(unittest.TestCase):
    def test_planned_sql_has_params(self) -> None:
        plan = planned_sql_plan(
            "query_metric",
            {
                "metric_id": "overdue_rate",
                "filters": {"region": "华东"},
                "start": "2026-08",
                "end": "2026-10",
                "dimensions": [],
                "mode": "scalar",
            },
            data_start="2024-11",
            data_end="2026-10",
        )
        self.assertIsNotNone(plan)
        self.assertIn("SELECT", plan.sql.upper())
        # 参数必须与 SQL 一起返回：探针依赖它复现真实执行
        self.assertEqual(plan.params[:2], ["2026-08", "2026-10"])
        self.assertIn("华东", plan.params)

    def test_no_sql_tools(self) -> None:
        self.assertIsNone(planned_sql_plan("get_metric", {"metric_id": "overdue_rate"}))

    def test_python_metric_has_no_single_sql(self) -> None:
        plan = planned_sql_plan(
            "analyze_trend",
            {"metric_id": "expected_loss", "start": "2026-08", "end": "2026-10"},
        )
        self.assertIsNone(plan)

    def test_sql_structure_parsing(self) -> None:
        sql = (
            "SELECT industry, ROUND(SUM(overdue_amount), 8) AS value\n"
            "FROM v_loan_risk\n"
            "WHERE snapshot_month BETWEEN ? AND ? AND region = ?\n"
            "GROUP BY 1\nORDER BY value DESC"
        )
        structure = sql_structure(sql, ["2026-08", "2026-10", "华东"])
        self.assertTrue(structure.has_sql)
        self.assertEqual(structure.filter_count, 2)
        self.assertTrue(structure.has_group_by)
        self.assertTrue(structure.has_order_by)
        self.assertFalse(structure.has_limit)
        self.assertEqual(structure.aggregate_count, 2)
        self.assertEqual(structure.param_count, 3)
        self.assertEqual(structure.tables, ["v_loan_risk"])

    def test_join_count_is_zero_for_single_view(self) -> None:
        # 语义层是单视图模型，join_count 恒为 0；这条断言把它固定下来，
        # 避免以后误以为该特征有区分度。
        plan = planned_sql_plan(
            "query_metric",
            {
                "metric_id": "overdue_rate",
                "filters": {},
                "start": "2026-08",
                "end": "2026-10",
                "dimensions": ["industry"],
                "mode": "group",
            },
            data_start="2024-11",
            data_end="2026-10",
        )
        self.assertEqual(sql_structure(plan.sql).join_count, 0)


class TestFeatures(unittest.TestCase):
    def _context(self, **kwargs) -> RiskContext:
        base = dict(
            task_type="metric_query",
            metric_id="overdue_rate",
            planner="rules",
            question="华东地区最近三个月逾期率是多少？",
            dimensions=["industry"],
            filters={"region": "华东"},
            window_months=3,
            required_tools=["get_metric", "query_metric"],
            tool_name="query_metric",
            arguments={
                "metric_id": "overdue_rate",
                "filters": {"region": "华东"},
                "start": "2026-08",
                "end": "2026-10",
                "dimensions": ["industry"],
                "mode": "group",
            },
            data_start="2024-11",
            data_end="2026-10",
        )
        base.update(kwargs)
        return RiskContext(**base)

    def test_feature_keys_match_declared_columns(self) -> None:
        features = build_features(self._context())
        for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
            self.assertIn(column, features, f"缺少特征列 {column}")

    def test_no_wall_clock_feature(self) -> None:
        features = build_features(self._context())
        self.assertNotIn("elapsed_ms_before", features)
        for column in WALL_CLOCK_FEATURES:
            self.assertNotIn(column, features)

    def test_history_features_reflect_prior_steps(self) -> None:
        prior = [
            PriorStep(tool_name="query_metric", status="failed", error_type="timeout"),
            PriorStep(tool_name="analyze_trend", status="success"),
        ]
        features = build_features(self._context(prior_steps=prior, step_index=2))
        self.assertEqual(features["steps_done"], 2.0)
        self.assertEqual(features["prior_error_count"], 1.0)
        self.assertEqual(features["prior_timeout_count"], 1.0)
        self.assertEqual(features["step_index"], 2.0)

    def test_complexity_increases_with_dimensions(self) -> None:
        low = build_features(self._context(dimensions=[], filters={}, window_months=1))
        high = build_features(
            self._context(
                dimensions=["industry", "customer_type"],
                filters={"region": "华东", "credit_rating": "A"},
                window_months=24,
            )
        )
        self.assertGreater(
            high["task_complexity_score"], low["task_complexity_score"]
        )

    def test_leakage_assertion(self) -> None:
        with self.assertRaises(ValueError):
            assert_no_leakage(list(NUMERIC_FEATURES) + ["step_failed"])
        with self.assertRaises(ValueError):
            assert_no_leakage(list(NUMERIC_FEATURES) + ["elapsed_ms_before"])
        # 正常集合应当通过
        assert_no_leakage(list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES))


class TestLabels(unittest.TestCase):
    def _steps(self, statuses: list[tuple[str, str, str]]) -> list[dict]:
        """构造步骤行：(step_type, tool_name, status)。"""
        rows = []
        for index, (step_type, tool_name, status) in enumerate(statuses, start=1):
            rows.append(
                {
                    "step_id": f"S{index:02d}",
                    "task_id": "RL-0001",
                    "step_type": step_type,
                    "tool_name": tool_name,
                    "status": status,
                    "error": "boom" if status == "failed" else None,
                    "latency_ms": 1.0,
                    "attempt": 1,
                }
            )
        return rows

    def test_planning_success_does_not_mask_first_attempt(self) -> None:
        # get_metric 成功、query_metric 失败 -> 首次执行失败=True
        steps = self._steps(
            [
                ("planning", "", "success"),
                ("tool", "get_metric", "success"),
                ("tool", "query_metric", "failed"),
            ]
        )
        labels = build_task_labels({"task_id": "RL-0001", "status": "failed"}, steps)
        self.assertTrue(labels.first_attempt_failed)
        self.assertTrue(labels.final_task_failed)

    def test_recovered_failure_is_not_final_failure(self) -> None:
        # 首次执行失败但重试成功 -> 仅 first_attempt_failed
        steps = self._steps(
            [
                ("tool", "get_metric", "success"),
                ("tool", "query_metric", "failed"),
                ("tool", "query_metric", "success"),
            ]
        )
        labels = build_task_labels({"task_id": "RL-0001", "status": "completed"}, steps)
        self.assertTrue(labels.first_attempt_failed)
        self.assertFalse(labels.final_task_failed)

    def test_metadata_tool_failure_is_not_first_execution_failure(self) -> None:
        # get_metric 失败不算"首次执行失败"（它不执行 SQL）
        steps = self._steps(
            [
                ("tool", "get_metric", "failed"),
                ("tool", "query_metric", "success"),
            ]
        )
        labels = build_task_labels({"task_id": "RL-0001", "status": "completed"}, steps)
        self.assertFalse(labels.first_attempt_failed)
        self.assertFalse(labels.final_task_failed)

    def test_quality_failure_is_distinct(self) -> None:
        steps = self._steps(
            [
                ("tool", "get_metric", "success"),
                ("tool", "query_metric", "success"),
            ]
        )
        labels = build_task_labels(
            {"task_id": "RL-0001", "status": "completed"},
            steps,
            validation={
                "status": "partial",
                "evidence_coverage": 0.5,
                "unsupported_claims": 3,
            },
        )
        self.assertFalse(labels.first_attempt_failed)
        self.assertFalse(labels.final_task_failed)
        self.assertTrue(labels.quality_failed)

    def test_step_labels_skip_non_execution_steps(self) -> None:
        steps = self._steps(
            [
                ("planning", "", "success"),
                ("tool", "query_metric", "success"),
                ("report", "", "success"),
            ]
        )
        labels = step_labels(steps)
        self.assertEqual(len(labels), 2)
        self.assertEqual(labels[0]["step_type"], "planning")


class TestFaultInjector(unittest.TestCase):
    def test_deterministic(self) -> None:
        injector = FaultInjector(rate=0.5)
        args = {"metric_id": "overdue_rate", "start": "2026-08", "end": "2026-10"}
        first = injector.plan("RL-0001", "query_metric", 1, args)
        second = injector.plan("RL-0001", "query_metric", 1, args)
        self.assertEqual(
            first.error_type if first else None,
            second.error_type if second else None,
        )

    def test_zero_rate_never_injects(self) -> None:
        injector = FaultInjector(rate=0.0)
        args = {"metric_id": "overdue_rate", "start": "2026-08", "end": "2026-10"}
        for index in range(50):
            self.assertIsNone(injector.plan("RL-0001", "query_metric", index, args))

    def test_non_sql_tool_never_injected(self) -> None:
        injector = FaultInjector(rate=1.0)
        self.assertIsNone(injector.plan("RL-0001", "get_metric", 1, {}))

    def test_failure_probability_grows_with_complexity(self) -> None:
        injector = FaultInjector(rate=0.1)
        simple = injector.failure_probability(
            {"dimensions": [], "filters": {}, "start": "2026-10", "end": "2026-10"}
        )
        complex_ = injector.failure_probability(
            {
                "dimensions": ["industry", "customer_type", "region"],
                "filters": {"region": "华东", "industry": "制造业"},
                "start": "2024-11",
                "end": "2026-10",
            }
        )
        self.assertGreater(complex_, simple)

    def test_error_type_follows_metric_tool_compatibility(self) -> None:
        injector = FaultInjector(rate=1.0)
        # 时序工具 + Python 指标 -> unsupported_operation
        error_type = injector.choose_error_type(
            "analyze_trend", {"metric_id": "expected_loss"}
        )
        self.assertEqual(error_type, "unsupported_operation")


class TestEnhancedValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.db = Path(__file__).resolve().parents[1] / "data" / "risklens.db"
        if not self.db.exists():
            self.skipTest("演示数据库不存在，跳过")
        self.validator = EnhancedValidator(self.db)

    def test_unknown_filter_dimension_is_dropped(self) -> None:
        result = self.validator.inspect(
            "query_metric",
            {
                "metric_id": "overdue_rate",
                "filters": {"province": "江苏"},
                "start": "2026-08",
                "end": "2026-10",
                "dimensions": [],
                "mode": "scalar",
            },
            data_start="2024-11",
            data_end="2026-10",
            metric_id="overdue_rate",
        )
        self.assertTrue(result.changed)
        self.assertEqual(result.fixed_arguments["filters"], {})
        self.assertEqual(result.defects[0].kind, "unknown_filter_dimension")

    def test_window_out_of_range_is_clamped(self) -> None:
        result = self.validator.inspect(
            "query_metric",
            {
                "metric_id": "overdue_rate",
                "filters": {},
                "start": "2019-01",
                "end": "2019-06",
                "dimensions": [],
                "mode": "scalar",
            },
            data_start="2024-11",
            data_end="2026-10",
            metric_id="overdue_rate",
        )
        self.assertTrue(result.changed)
        # 窗口整体平移进数据范围，且保持窗口长度不变
        self.assertEqual(result.fixed_arguments["start"], "2024-06")
        self.assertEqual(result.fixed_arguments["end"], "2024-11")

    def test_overlapping_windows_are_separated(self) -> None:
        # 归因工具：基期与当期重叠会让归因恒等式失去意义
        result = self.validator.inspect(
            "attribute_risk_change",
            {
                "metric_id": "overdue_rate",
                "filters": {},
                "base_start": "2024-11",
                "base_end": "2024-11",
                "current_start": "2024-11",
                "current_end": "2026-10",
                "dimensions": ["industry"],
            },
            data_start="2024-11",
            data_end="2026-10",
            metric_id="overdue_rate",
        )
        self.assertTrue(result.changed)
        kinds = [d.kind for d in result.defects]
        self.assertIn("overlapping_windows", kinds)
        # 修复后基期必须严格早于当期
        self.assertLess(
            result.fixed_arguments["base_end"], result.fixed_arguments["current_start"]
        )

    def test_param_level_faults_are_all_detected(self) -> None:
        # 4.5 的关键前提：参数层缺陷必须能被执行前校验发现并修复
        from risklens.failure.faults import ParamLevelInjector

        injector = ParamLevelInjector(rate=1.0)
        base = {
            "metric_id": "overdue_rate",
            "filters": {"region": "华东"},
            "start": "2026-08",
            "end": "2026-10",
            "dimensions": ["industry"],
            "mode": "group",
        }
        for fault_class in injector.classes:
            corrupted = injector.corrupt(
                fault_class, "query_metric", dict(base),
                data_start="2024-11", data_end="2026-10",
            )
            result = self.validator.inspect(
                "query_metric", corrupted,
                data_start="2024-11", data_end="2026-10",
                metric_id="overdue_rate",
            )
            self.assertTrue(result.changed, f"{fault_class} 未被检出")
            self.assertTrue(result.defects, f"{fault_class} 未产生缺陷记录")

    def test_internal_fields_not_leaked_to_tool(self) -> None:
        result = self.validator.inspect(
            "query_metric",
            {
                "metric_id": "overdue_rate",
                "filters": {},
                "start": "2026-08",
                "end": "2026-10",
                "dimensions": [],
                "mode": "scalar",
            },
            data_start="2024-11",
            data_end="2026-10",
            metric_id="overdue_rate",
        )
        self.assertNotIn("_data_start", result.fixed_arguments)
        self.assertNotIn("_data_end", result.fixed_arguments)

    def test_valid_arguments_unchanged(self) -> None:
        arguments = {
            "metric_id": "overdue_rate",
            "filters": {"region": "华东"},
            "start": "2026-08",
            "end": "2026-10",
            "dimensions": ["industry"],
            "mode": "group",
        }
        result = self.validator.inspect(
            "query_metric",
            arguments,
            data_start="2024-11",
            data_end="2026-10",
            metric_id="overdue_rate",
        )
        self.assertFalse(result.changed)
        self.assertEqual(result.fixed_arguments["filters"], {"region": "华东"})


class TestRiskGates(unittest.TestCase):
    def test_rule_gate_escalates_on_complexity(self) -> None:
        gate = RuleRiskGate()
        simple = gate.decide({"task_complexity_score": 0.05, "sql_length": 50})
        complex_ = gate.decide(
            {
                "task_complexity_score": 0.9,
                "sql_length": 900,
                "task_type": "comprehensive_diagnosis",
                "n_dimensions": 3,
            }
        )
        self.assertEqual(simple.action, ACTION_NORMAL)
        self.assertEqual(complex_.action, ACTION_ENHANCED)

    def test_model_gate_falls_back_on_error(self) -> None:
        class Broken:
            def predict_proba(self, matrix):
                raise RuntimeError("boom")

        gate = ModelRiskGate(Broken(), threshold=0.5)
        decision = gate.decide({"task_complexity_score": 0.9})
        # 模型不可用时必须退回常规路径，而不是崩溃
        self.assertEqual(decision.action, ACTION_NORMAL)
        self.assertEqual(decision.source, "fallback")


class _UnsupportedModel:
    """带 predict_proba 但不在安全白名单内的模型：导出必须被拒绝。"""

    def predict_proba(self, matrix):
        return np.array([[0.3, 0.7]])


def _linear_fixture(feature_count: int = 2, columns: list[str] | None = None):
    """训练一个可导出的线性模型（StandardScaler + LogisticRegression）。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.RandomState(7)
    X = rng.normal(size=(60, feature_count))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    )
    model.fit(pd.DataFrame(X, columns=columns) if columns else X, y)
    return model, X


class TestSafeModelArtifact(unittest.TestCase):
    """Batch 1A：安全制品加载与拒绝行为。"""

    def setUp(self) -> None:
        from risklens.failure.modeling import FeatureEncoder

        self.encoder = FeatureEncoder(
            ["sql_length", "n_dimensions"],
            ["tool_name"],
            {"tool_name": ["query_metric", "analyze_trend"]},
        )

    def _save(self, directory: str) -> Path:
        from risklens.failure.modeling import save_model

        # 特征数与编码器展开后的列数一致（含 one-hot 类别列）
        model, X = _linear_fixture(
            len(self.encoder.feature_order), self.encoder.feature_order
        )
        frame = pd.DataFrame(X, columns=self.encoder.feature_order)
        return save_model(
            model,
            self.encoder,
            Path(directory) / "model.json",
            threshold=0.5,
            sample_matrix=frame,
        )

    def test_safe_roundtrip_preserves_predictions(self) -> None:
        from risklens.failure.safe_model import load_artifact

        with tempfile.TemporaryDirectory() as tmp:
            path = self._save(tmp)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["format_version"], 1)
            self.assertEqual(payload["model_type"], "logistic_regression")
            self.assertNotIn("model_b64", payload)

            artifact = load_artifact(path)
            features = {
                "sql_length": 1.0,
                "n_dimensions": -0.5,
                "tool_name": "analyze_trend",
            }
            frame = artifact.encoder.transform_frame(features)
            score = float(artifact.model.predict_proba(frame)[0][1])
            self.assertTrue(0.0 <= score <= 1.0)

            gate = ModelRiskGate.from_file(path, threshold=0.5)
            self.assertEqual(gate.threshold, 0.5)
            self.assertEqual(gate.feature_order, self.encoder.feature_order)
            decision = gate.decide(features)
            self.assertEqual(decision.source, "model")
            self.assertAlmostEqual(decision.risk_score, score, places=9)

    def test_lightgbm_export_if_available(self) -> None:
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            self.skipTest("lightgbm 未安装")
        from lightgbm import LGBMClassifier

        from risklens.failure.modeling import save_model
        from risklens.failure.safe_model import load_artifact

        rng = np.random.RandomState(3)
        X = rng.normal(size=(80, 2))
        y = (X[:, 0] > 0).astype(int)
        model = LGBMClassifier(n_estimators=8, max_depth=3, verbose=-1, random_state=0)
        model.fit(pd.DataFrame(X, columns=["a", "b"]), y)
        from risklens.failure.modeling import FeatureEncoder

        encoder = FeatureEncoder(["a", "b"], [], {})
        with tempfile.TemporaryDirectory() as tmp:
            path = save_model(
                model,
                encoder,
                Path(tmp) / "tree.json",
                sample_matrix=pd.DataFrame(X, columns=["a", "b"]),
            )
            artifact = load_artifact(path)
            self.assertEqual(artifact.model_type, "tree_ensemble")
            prob = artifact.model.predict_proba(pd.DataFrame(X[:5], columns=["a", "b"]))[:, 1]
            expected = model.predict_proba(pd.DataFrame(X[:5], columns=["a", "b"]))[:, 1]
            self.assertLess(float(np.max(np.abs(prob - expected))), 1e-9)

    def test_unsupported_model_type_rejected_on_export(self) -> None:
        from risklens.failure.modeling import save_model
        from risklens.failure.safe_model import UnsupportedModelTypeError

        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(UnsupportedModelTypeError):
            save_model(_UnsupportedModel(), self.encoder, Path(tmp) / "m.json")

    def test_legacy_pickle_payload_rejected(self) -> None:
        import pickle

        from risklens.failure.safe_model import ModelArtifactError, load_artifact

        legacy = {
            "threshold": 0.5,
            "feature_order": ["sql_length"],
            "numeric": ["sql_length"],
            "categorical": [],
            "categories": {},
            "model_b64": base64.b64encode(pickle.dumps({"x": 1})).decode("ascii"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaises(ModelArtifactError) as ctx:
                load_artifact(path)
            self.assertIn(ctx.exception.code, {"unsupported_model_artifact_version", "legacy_model_artifact_rejected"})

    def test_old_format_version_rejected(self) -> None:
        from risklens.failure.safe_model import ModelArtifactFormatError, load_artifact

        with tempfile.TemporaryDirectory() as tmp:
            path = self._save(tmp)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["format_version"] = 99
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ModelArtifactFormatError) as ctx:
                load_artifact(path)
            self.assertEqual(ctx.exception.code, "unsupported_model_artifact_version")

    def test_corrupt_file_rejected(self) -> None:
        from risklens.failure.safe_model import ModelArtifactError, load_artifact

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ModelArtifactError):
                load_artifact(path)

    def test_oversized_file_rejected(self) -> None:
        from risklens.failure import safe_model

        with tempfile.TemporaryDirectory() as tmp:
            path = self._save(tmp)
            original = safe_model.MAX_ARTIFACT_BYTES
            safe_model.MAX_ARTIFACT_BYTES = 32
            try:
                with self.assertRaises(safe_model.ModelArtifactFormatError) as ctx:
                    safe_model.load_artifact(path)
                self.assertEqual(ctx.exception.code, "model_artifact_too_large")
            finally:
                safe_model.MAX_ARTIFACT_BYTES = original

    def test_non_finite_parameters_rejected(self) -> None:
        from risklens.failure.safe_model import ModelArtifactFormatError, load_artifact

        with tempfile.TemporaryDirectory() as tmp:
            path = self._save(tmp)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["model_parameters"]["coef"][0] = float("nan")
            # json 默认会写出 NaN 字面量；加载端必须按非有限数值拒绝
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ModelArtifactFormatError):
                load_artifact(path)

    def test_feature_order_mismatch_rejected(self) -> None:
        from risklens.failure.safe_model import ModelArtifactFormatError, load_artifact

        with tempfile.TemporaryDirectory() as tmp:
            path = self._save(tmp)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["feature_order"] = list(reversed(payload["feature_order"]))
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ModelArtifactFormatError):
                load_artifact(path)

    def test_unsupported_model_type_in_file_rejected(self) -> None:
        from risklens.failure.safe_model import UnsupportedModelTypeError, load_artifact

        with tempfile.TemporaryDirectory() as tmp:
            path = self._save(tmp)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["model_type"] = "neural_net"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(UnsupportedModelTypeError):
                load_artifact(path)

    def test_missing_model_means_gate_disabled(self) -> None:
        from risklens.agent import RiskLensAgent

        agent = RiskLensAgent(planner_mode="rules", recorder=TraceRecorder(enabled=False))
        self.assertIsNone(agent.executor.risk_gate)
        self.assertIsNone(agent.executor.validator)

    def test_encoder_order_matches_training(self) -> None:
        from risklens.failure.modeling import build_encoder

        df = pd.DataFrame(
            {
                "sql_length": [100, 200],
                "tool_name": ["query_metric", "analyze_trend"],
            }
        )
        encoder = build_encoder(df, feature_columns=["sql_length", "tool_name"])
        self.assertEqual(
            encoder.feature_order, ["sql_length", "tool_name=analyze_trend", "tool_name=query_metric"]
        )


class TestModeling(unittest.TestCase):
    def _frame(self) -> pd.DataFrame:
        rows = []
        for task in range(20):
            for step in range(3):
                row = {
                    "task_id": f"RL-{task:04d}",
                    "step_id": f"{task}-{step}",
                    "step_index": step,
                    "tool_name": "query_metric",
                    "step_failed": int((task + step) % 5 == 0),
                    "first_attempt_failed": int(task % 5 == 0),
                    "final_task_failed": int(task % 7 == 0),
                    "task_type": "metric_query",
                    "metric_id": "overdue_rate",
                    "planner": "rules",
                    "metric_source": "v_loan_risk",
                }
                # 补齐全部数值特征，保证 prepare_matrix 的缺列检查能通过
                for column in NUMERIC_FEATURES:
                    row[column] = 0.0
                row["task_complexity_score"] = 0.1 * (task % 5)
                row["sql_length"] = 100 * (task % 5)
                row["question_length"] = 10 * (task % 5)
                row["window_months"] = 3 * (task % 5)
                row["n_dimensions"] = task % 3
                row["n_filters"] = task % 2
                row["steps_done"] = step
                row["prior_error_count"] = step % 2
                rows.append(row)
        return pd.DataFrame(rows)

    def test_leakage_check_rejects_forbidden(self) -> None:
        df = self._frame()
        with self.assertRaises(ValueError):
            prepare_matrix(df, "step_failed", feature_columns=["sql_length", "step_failed"])

    def test_leakage_check_rejects_wall_clock(self) -> None:
        df = self._frame()
        with self.assertRaises(ValueError):
            prepare_matrix(
                df, "step_failed", feature_columns=["sql_length", "elapsed_ms_before"]
            )

    def test_grouped_split_keeps_task_together(self) -> None:
        df = self._frame()
        train_mask, test_mask = grouped_split(df, test_size=0.3, seed=7)
        train_tasks = set(df.loc[train_mask, "task_id"])
        test_tasks = set(df.loc[test_mask, "task_id"])
        self.assertFalse(train_tasks & test_tasks)
        self.assertTrue(test_tasks)

    def test_leakage_report_flags(self) -> None:
        df = self._frame()
        report = leakage_report(df, NUMERIC_FEATURES + CATEGORICAL_FEATURES)
        self.assertTrue(report["leakage_safe"])
        self.assertEqual(report["forbidden_features_present"], [])
        self.assertEqual(report["wall_clock_features_present"], [])

    def test_prepare_matrix_encodes_categoricals(self) -> None:
        df = self._frame()
        X, y, columns = prepare_matrix(df, "step_failed")
        self.assertIn("task_type=metric_query", columns)
        self.assertEqual(len(X), len(df))
        self.assertEqual(len(y), len(df))
        # 数值列不应出现 NaN
        self.assertFalse(X.isna().any().any())

    def test_column_order_matches_encoder(self) -> None:
        # 训练矩阵与推理编码器必须列完全一致，否则模型包在线上静默失效
        from risklens.failure.modeling import build_encoder

        df = self._frame()
        _, _, columns = prepare_matrix(df, "step_failed")
        encoder = build_encoder(df)
        self.assertEqual(list(columns), list(encoder.feature_order))


if __name__ == "__main__":
    unittest.main()
