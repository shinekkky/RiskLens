# RiskLens — Batch 1：Runtime 安全与终态可靠性

对应审计报告 [`batch-0-runtime-audit.md`](batch-0-runtime-audit.md) 的 R01–R05。
本批只修复运行时边界，不新增 Agent、不引入并行调度、不重写业务分析算法。

---

## A. 实施摘要

| 问题 | 状态 | 说明 |
| --- | --- | --- |
| R01 截止时间只是准入检查 | **PARTIAL → 已建立请求级 Deadline** | 请求入口创建唯一 `Deadline`，规划 / 工具 / SQL / 验证 / 报告共享预算；SQLite 通过 progress handler 在查询执行中取消。非 SQL 同步计算（图表、纯 Python 统计）仍只能在阶段边界检查，见 E。 |
| R02 异常可留下 `running` / 失败被降级 | **已修复** | 终态由 `AgentState.finish()` 单次不可逆写入；请求边界统一收尾；报告/图表/Trace 故障只记录自身状态，不覆盖执行终态。 |
| R03 模型包可执行反序列化 | **已修复** | 删除 `pickle.loads` 路径，改为版本化纯数据制品（`logistic_regression` / `tree_ensemble`），逐字段校验；旧格式明确拒绝且无回退。 |
| R04 恢复可能改变业务语义 | **已修复（运行时边界）** | 计划冻结为 `TaskContract`；缩窗口重试、换指标/任务类型重规划、去掉过滤或维度的预检修复均被拒绝执行。完整 replan 队列与证据版本治理仍属 Batch 2。 |
| R05 验证异常可能放行 | **已修复** | 验证状态分为 `verified / unverified / rejected / verification_error`；非 verified 不得进入 `completed`，报告不再把未验证数字放进“已验证事实”。 |

**现有业务行为的变化**（均为安全要求导致，非算法改动）：

1. 超时/查询错误触发的「缩小窗口重试」在运行时被拒绝（策略层仍返回 retry，执行器拒绝应用），任务以失败/部分完成结束，而不是用更窄范围的结果冒充原问题。
2. `metric_not_found` / `unsupported_operation` 触发的更换指标、改变任务类型的重规划被拒绝。只有重新推导出**完全等价**计划的 replan 才允许执行。
3. 执行前强化校验（本地失败预测实验）如果修正后的参数不再满足原始过滤/窗口/指标约束，同样被拒绝；实验数据中的错误分布因此变化。
4. `RuleBasedPlanner.plan()` 增加可选 `timeout` 参数（协议统一，规则规划不消耗它）。
5. `save_model()` 只导出安全制品；`XGBoost` / `RandomForest` 等不在白名单的模型会在导出时明确报错，而不是落盘一个不可安全加载的包。
6. 截止时间在报告阶段前耗尽时，任务判定为 `timed_out`，不再以 `completed` 交付一个没有报告的请求。

---

## B. 架构变化

### B.1 Deadline 链路

```text
AgentExecutor.run()
  └─ Deadline(MAX_TASK_SECONDS, clock=self.clock)     ← 请求入口，唯一实例
       ├─ deadline_scope(deadline)                     ← ContextVar 绑定当前请求
       ├─ Planner.plan(timeout=deadline.child_timeout(PLANNER_TIMEOUT_SECONDS))
       ├─ 每工具 / 每次 retry / 每次 replan 尝试前 deadline.check()
       ├─ query_df() → SQLite set_progress_handler → 到期返回 1 → QueryTimeout
       ├─ 验证后 deadline.check("report") → 耗尽则 timed_out
       └─ finalize → 单次 finish → Trace 终态
```

- 时钟通过 `AgentExecutor(clock=...)` 注入；测试使用 `FakeClock`，不真实等待。
- 单步预算 = `min(配置值, 剩余时间)`；retry / replan **不重置**总预算。
- LLM Planner 的 SDK 调用使用同一剩余预算，并关闭 SDK 自动重试（`max_retries=0`），重试预算统一由 Runtime 控制。

### B.2 任务状态机

```text
running ──┬──> completed
          ├──> partial      （辅助工具失败 / 校验未完全通过）
          ├──> failed       （核心失败 / 安全拒绝 / 校验拒绝或异常）
          ├──> timed_out    （共享 Deadline 耗尽）
          └──> cancelled    （保留：本批未产生取消入口）
```

- 终态不可逆；重复或冲突写入返回 `False` 并保留原终态。
- `finished_at` 之外的 `validation_status`、`report_status` 独立记录，互不覆盖。

### B.3 超时处理方式

| 阶段 | 方式 | 是否硬取消 |
| --- | --- | --- |
| Planner（LLM） | SDK `timeout` + 关闭 SDK 重试 + 调用前后 `deadline.check` | 网络请求由 SDK 超时终止 |
| SQL 查询 | SQLite `progress_handler`，每 1000 条虚拟机指令检查剩余时间 | **是**：执行过程中中断，抛 `QueryTimeout` |
| 工具（纯 Python） | 调用前检查、调用后检查 | 否：无法抢占已在执行的计算 |
| 图表 / 报告 | 阶段前检查；渲染中途到期则跳过后续工作 | 否：matplotlib 渲染不可抢占 |

### B.4 证据校验与报告状态分离

```text
execution_status : running/completed/partial/failed/timed_out
validation_status: verified/unverified/rejected/verification_error
report_status    : generated/failed/skipped
```

- `_verify()` 捕获验证器异常与无效结构，绝不把默认空结果当成通过。
- 只有 `verified` 才允许 `completed`；`rejected`/`verification_error` → `failed`；`unverified` → `partial`。
- 报告在非 verified 时使用“未经验证的数据事实”标题并加警示；`AgentResult.facts()` 在非 verified 时返回空列表。

### B.5 安全模型制品

```json
{
  "format_version": 1,
  "model_type": "tree_ensemble | logistic_regression",
  "feature_names": [...],
  "feature_order": [...],
  "numeric": [...], "categorical": [...], "categories": {...},
  "model_parameters": {"trees": [...]} | {"mean": [...], "scale": [...], "coef": [...], "intercept": 0.0},
  "threshold": 0.5,
  "metadata": {"target": "step_failed", "export_deviation": 0.0}
}
```

加载端校验：文件大小上限、JSON 合法性、版本、模型类型白名单、特征顺序与编码器一致、数值有限性、树深/节点/树数上限。任何失败抛出 `ModelArtifactError`，没有 pickle 兼容路径。
导出端可用真实样本做等价性自检（默认在 `failure-study train` 中传入），安全推理与原始模型偏差 > 1e-6 时拒绝落盘。

---

## C. 文件修改清单

| 文件 | 目的 | 核心实现 | 影响 |
| --- | --- | --- | --- |
| `src/risklens/agent/deadline.py`（新增） | 请求级预算 | `Deadline` / `DeadlineExpired`，可注入时钟 | 全部执行阶段 |
| `src/risklens/agent/contract.py`（新增） | 冻结业务语义 | `TaskContract.from_plan/violations/compatible_plan` | 工具执行、恢复、预检 |
| `src/risklens/failure/safe_model.py`（新增） | 安全制品 | 导出、纯 Python 推理、逐字段校验 | `ModelRiskGate`、`save_model` |
| `src/risklens/agent/state.py` | 终态与状态分离 | `TaskStatus`、`finish()`、`validation_status/report_status/degraded` | 执行器、结果对象 |
| `src/risklens/agent/executor.py` | 预算 / 契约 / 收尾 | 重写 `run()`、`_execute`、`_run_tool`、`_verify`、`_build_outputs`、`_finalize` | 全链路 |
| `src/risklens/db.py` | SQL 取消 | `deadline_scope`、progress handler、`QueryTimeout` | 所有 SQL 工具 |
| `src/risklens/agent/planner.py` | Planner 预算 | `timeout` 参数、`max_retries=0` | LLM Planner |
| `src/risklens/agent/recovery.py` | 语义标记 | `RecoveryDecision.equivalent/semantic_changes` | 恢复决策 |
| `src/risklens/report/markdown.py` | 未验证结论隔离 | 非 verified 的事实区标题与警示 | 报告 |
| `src/risklens/tracing/recorder.py` | Trace 降级 | 全部读写降级、终态只写一次、`close` 幂等 | Trace |
| `src/risklens/tools/base.py` | 错误分类 | `QueryTimeout → timeout` | 工具错误 |
| `src/risklens/config.py` | 预算配置 | `PLANNER_TIMEOUT_SECONDS`、`SQL_TIMEOUT_SECONDS`、制品上限 | 配置 |
| `src/risklens/failure/intervention.py` | 安全加载 | `from_file` 使用 `load_artifact` | 风险门控 |
| `src/risklens/failure/modeling.py` | 安全导出 | `save_model` 导出纯数据 + 等价自检 | 训练流水线 |
| `src/risklens/failure/cli.py`、`scripts/run_failure_study.py` | 导出自检 | 传入真实样本矩阵 | 训练入口 |
| `src/risklens/agent/orchestrator.py` | 入口语义 | `risk_threshold` 默认 `None`，非法模型显式失败 | 对外入口 |
| `tests/test_runtime_termination.py`（新增）、`tests/test_failure.py` | 验证 | 见 D | 测试 |

未修改：十个工具的业务算法、评测数据集、README、演示数据生成器。

---

## D. 测试结果

环境：Windows 11 10.0.22621 / Git Bash，Python 3.14.7，SQLite 3.50.4，pytest 9.1.1，Ruff 0.17.6。
本地已有演示数据库；`RISKLENS_LLM_ENABLED=off`、`MPLBACKEND=Agg`，未调用真实 LLM。

| 检查 | 命令 | 结果 |
| --- | --- | --- |
| 原有 unittest | `python -m unittest discover -s tests -t . -v` | **200 通过 / 0 失败 / 0 跳过**（基线 165，新增 25 运行时 + 10 制品） |
| 原有 pytest | `python -m pytest` | **211 通过 / 0 失败 / 0 跳过**（基线 176） |
| Ruff | `python -m ruff check . --no-cache` | **133 条**（基线 139，净减 6；新增/改写的 Batch 1 模块为 0 条） |
| 评测 | 五组数据在临时目录复跑 | 50/50 |
| Git | `git diff --check` | 通过 |

新增测试覆盖：

- Deadline：剩余时间、`child_timeout` 取最小值、到期抛错、非法预算。
- 终态：单次写入、不可逆、禁止 finish 到 `running`。
- 执行链路：规划耗尽预算时零工具调用且 `timed_out`；retry 不重置预算（第二次尝试后截止，调用数 = 2）；replan 不重置预算（调用数 = 2）。
- 真正取消：`WITH RECURSIVE` 大查询在 0.25s 预算下被 SQLite 中途中止，抛 `QueryTimeout`，耗时 < 5s。
- 语义保持：缩窗口重试只调用一次并被拒绝（`semantics_changed`）；换指标 replan 被拒绝且指标不变；契约能识别过滤删除、窗口改变、指标替换。
- 终态矩阵：核心失败 `failed`、辅助失败 `partial`、验证器异常/无效结构 `verification_error`、验证拒绝 `rejected` 且报告出现“未经验证的数据事实”、图表异常不改变状态、报告写入失败独立记录、Trace 写失败不影响结果、数据库缺失返回 `failed`。
- 安全制品：新格式往返预测一致（线性 + LightGBM 树导出，偏差 < 1e-9）、旧 pickle 拒绝、版本/损坏/超大/非有限/特征顺序/模型类型拒绝、不提供模型时门控关闭。

未覆盖（见 E）：非 SQL 阻塞调用的硬取消、并发 Trace、跨 Python 版本。

---

## E. 未解决问题

1. **非 SQL 同步调用不能抢占。** 工具内部的纯 Python 统计、matplotlib 渲染无法在执行中取消，只在阶段边界检查。没有引入进程隔离——本批明确不重写十个工具。
2. **SQL 取消是协作式的。** `progress_handler` 依赖 SQLite 定期回调；被中断后连接随 `readonly_cursor` 关闭。极端情况下单条虚拟机指令过长，响应会延迟到下一次回调。
3. **Planner 只受 SDK 超时约束。** 已关闭 SDK 重试，但请求已经发出后无法比 SDK 的 timeout 更早终止。
4. **预检探针不受 Deadline 约束。** 本地风险门控的 `EnhancedValidator` 直接建立只读连接执行探针；这是可选实验路径，未接入 `deadline_scope`。
5. **计划版本与证据版本治理未完成。** 允许的 replan 会清空 `state.results`，但 `EvidenceStore` 中的旧条目仍保留；完整版本管理属 Batch 2。
6. **Trace 并发与 ID 分配未修复。** 只做了异常降级与终态单写；`next_task_id` / `step_id` 的并发问题、writer 生命周期属 Batch 3。
7. **取消入口未实现。** `TaskStatus.CANCELLED` 已定义但本批没有外部取消 API。
8. **仅验证 Python 3.14.7。** 未在 3.10/3.11/3.12 运行；未构建容器。
9. **失败研究数据分布变化。** 参数注入触发的“改过滤值”现在可能被契约拒绝并记为 `semantics_changed`；既有 PR-AUC/干预数字需在独立切分上重测，README 未改动。

---

## F. Git 状态

- 分支：`feature/failure-risk-study`
- Batch 1 开始前 HEAD：`6599ac9`
- 提交：
  - `14ef66c` — `chore: checkpoint failure-study work and batch 0 audit`（既有本地工作 + Batch 0 报告）
  - `ed013e4` — `fix(runtime): enforce safe model artifacts, deadlines, terminal states and semantics`（Batch 1 实现与测试）
  - 本报告提交见交付说明（`docs: add batch 1 delivery report`）
- remote：`origin` → `https://github.com/shinekkky/RiskLens.git`（已配置，**未推送**）
- 未提交的本地内容：`data/raw_backup_before_transition/`、`project_structure.txt`、`reports/*.json` 等生成物；`reports/latest_evaluation.json` 因评测运行被修改但未纳入提交。
- 演示数据、评测集、README 未被 Batch 1 修改。
