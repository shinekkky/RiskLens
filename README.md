# RiskLens

> 面向信贷风险分析的智能体：把「一句业务问题」变成「可回放的分析计划 + 证据化结论 + 可执行动作」。
> 链路：**Planner（任务 / 指标 / 维度 / 工具规划）→ 工具编排 → 只读 SQL 与统计归因 → 证据验证 → 报告与 Trace**。

项目以消费金融 / 信贷风控为业务背景，内置 24 个月、6000 笔贷款的合成数据（2024-11 ~ 2026-10），并**刻意注入**了一个真实可诊断的风险异常：华东地区住宿餐饮行业新客逾期率在最近数月显著恶化，同时该客群新增放款规模上升。

---

## 简历亮点（4 条）

1. **指标语义层**：从 0 搭建信贷风险指标语义层，统一 **17 个指标**（业务规模 / 资产质量 / 损失表现 / 客群结构 / 运营效率五类）的口径、来源视图、支持维度、方向与口径限制，SQL 生成、工具、报告与测试共用同一份定义，实现口径可追溯、可校验。
2. **Agent 规划与工具编排**：实现「自然语言 → `AnalysisPlan`（任务类型 / 指标 / 维度 / 时间窗口 / 工具集）→ **10 个注册工具**编排」的分析链路，覆盖指标查询、趋势、异常诊断、风险归因、客户名单、集中度 5 类任务；LLM Planner 输出受 JSON Schema 约束，规则 Planner 兜底，计划必须通过指标、维度、窗口与工具白名单四重校验。
3. **异常诊断与风险归因**：基于 MAD 稳健 Z 分数、EWMA 控制图与滚动基线变点检测识别逾期率异常，构建「风险效应 / 结构效应 / 交互效应」归因模型，将逾期率变化分解到行业 × 客户类型 × 新老客，自动输出高风险客户名单与处置建议；演示数据中定位到住宿餐饮行业贡献 65.5% 的逾期率增幅。
4. **证据验证与执行可靠性**：设计 `evidence_id → 工具参数 → SQL → 结果 → 指标口径快照` 的可回放证据链，用独立 Python 校验器完成数值一致性、口径、时间窗口、归因恒等式与证据覆盖五项检查；按错误类型实现重试 / 重规划 / 停止策略（安全边界永不重试），并把规划、工具、恢复、验证、报告全过程持久化到 SQLite Trace；**174 个自动化测试全部通过**，Agent 行为评测 5 类 50 条用例全部通过。
5. **失败预测与风险感知干预**：从 Trace 反推「决策时点可观测」特征，用 LR / RandomForest / XGBoost / LightGBM 预测下一步执行失败概率（PR-AUC 0.90 vs 常数基线 0.19）；高风险任务自动进入强化校验 / Schema 检查 / 执行前探针，240 任务对照实验显示**最终任务失败率从 46.3% 降到 29.2%（-17.1pp），而固定规则只降 3.3pp**；且 ML 只用 261 次增强（固定规则 469 次）就修复了 111 个缺陷 —— 证明**预测精度比无差别加强校验更关键**，干预代价可控。

---

## 一、业务问题

系统不满足于「展示逾期率上升」，而是继续回答：

1. 哪个行业、哪类客群贡献了主要增量？
2. 是同一客群内部风险恶化，还是高风险客群占比上升？
3. 新增客户与存量客户各自贡献多少？
4. 哪些客户需要优先处置？
5. 结论中的每个数字能否被复算、每个判断是否有证据？

示例问题：

```text
华东地区最近三个月逾期率为什么上升？
各行业放款金额排名TOP5
新客和老客的逾期率对比
最近一年逾期率趋势
各行业放款集中度 HHI 变化
哪些客户风险最高？
预期损失是多少？
```

---

## 二、系统架构

```text
用户提出业务问题
        ↓
① Planner：识别任务类型 / 指标 / 维度 / 窗口 / 工具      agent/planner.py
        ↓
② PlanValidator：指标、维度、时间窗口、工具白名单校验     agent/planner.py
        ↓
③ Tool 编排：按数据依赖固定顺序调度 10 个工具            agent/executor.py + tools/
        ↓
④ 只读 SQL：参数绑定 + 只读 URI + 授权器 + 表白名单      db.py + nl2sql/
        ↓
⑤ 统计与归因：趋势 / 异常 / 归因 / 集中度 / 客户名单     analysis/
        ↓
⑥ 结论生成：事实 / 可能原因 / 业务假设 / 建议动作         agent/narrative.py
        ↓
⑦ 证据验证：五项独立检查，失败则降级任务状态              analysis/validation.py
        ↓
⑧ 报告与 Trace：Markdown + 图表 + 可回放执行链路         report/ + tracing/
```

规划、工具、恢复、验证、报告每一步都会写入 Trace（SQLite），报告中可回放每一步的耗时、工具参数、SQL 与输出摘要。

---

## 三、核心能力

| 能力 | 工具 | 实现 |
| --- | --- | --- |
| 指标定义 | `get_metric` | 语义层目录：口径、来源、维度、限制 |
| 指标查询 | `query_metric` | 参数化 SQL；`expected_loss` / HHI 等由 Python 计算 |
| 趋势与变点 | `analyze_trend` | 首末变化、极值、滚动基线 + MAD 稳健 Z 变点 |
| 异常诊断 | `detect_anomaly` | 稳健 Z 分数 + EWMA 控制图 |
| 风险归因 | `attribute_risk_change` | 风险效应 / 结构效应 / 交互效应分解 |
| 客户名单 | `rank_risky_customers` | 风险暴露打分 + 处置标签 |
| 集中度 | `get_concentration` | HHI、CR3、份额迁移 |
| Schema 检索 | `get_schema` | 表 / 字段语义注册表 |
| 安全 SQL | `execute_sql` | 只读 / 白名单 / 单语句校验后执行 |
| 证据验证 | `verify_evidence` | 数值、口径、窗口、恒等式、覆盖率五项检查 |

### 指标口径（节选）

| 指标 | 口径 | 公式 |
| --- | --- | --- |
| 逾期率（金额口径） | 当期逾期金额 / 当期应还金额，贷款×月快照 | `SUM(overdue_amount) / SUM(due_amount)` |
| 逾期贷款率（笔数口径） | 存在逾期的贷款笔数 / 在贷贷款笔数 | `SUM(CASE WHEN overdue_amount > 0 THEN 1 ELSE 0 END) / COUNT(*)` |
| M3+ 不良率 | 逾期 ≥ 90 天余额 / 总在贷余额 | `SUM(CASE WHEN overdue_days >= 90 THEN balance END) / SUM(balance)` |
| 核销率 | 当期核销金额 / 期末在贷余额（未年化） | `SUM(write_off_amount) / SUM(balance)` |
| 新客放款占比 | 新客放款额 / 总放款额 | `SUM(CASE WHEN customer_type='新客' THEN amount END) / SUM(amount)` |
| 行业集中度 HHI | 各行业放款份额平方和 × 10000 | `Σ(share²) × 10000` |
| 预期损失（EL） | PD × LGD × EAD，组合级估算 | Python：PD 为评级维度 12 个月滚动违约率，LGD = 1 - 历史回收率（缺省 55%） |

完整目录见 [`src/risklens/semantic/catalog.py`](src/risklens/semantic/catalog.py)，或执行 `python -m risklens metrics --verbose`。

### 归因恒等式

```text
Δr = Σ(w_base × Δr)  +  Σ(r_base × Δw)  +  Σ(Δw × Δr)
      风险效应            结构效应            交互效应
```

- **风险效应**：同一客群内部风险恶化（存量风险上升）
- **结构效应**：高风险客群占比上升（新增业务向高风险客群倾斜）
- **交互效应**：两者共同作用

三项之和严格等于总逾期率变化，报告中会同时给出绝对值（pp）与贡献占比，并由 `attribution_identity` 校验器逐组核对。

### Agent 可靠性设计

| 环节 | 实现 |
| --- | --- |
| 计划即契约 | `AnalysisPlan` 固定字段；LLM 只做意图识别、指标选择与工具规划，**不计算指标、不生成数字** |
| 计划校验 | 指标 / 维度 / 过滤值 / 时间窗口（1~36 个月）/ 工具白名单；任务类型有最少工具约束 |
| 工具编排 | 按数据依赖固定顺序执行，不允许 Planner 任意排序 |
| 错误恢复 | 按错误类型区分：安全边界 / 空数据 / 校验失败 → 停止；指标不存在 / Schema 不匹配 / 不支持操作 → 重规划（≤1 次）；超时 / 查询错误 / 临时失败 → 重试（≤2 次，并缩小窗口） |
| 执行预算 | 最多 24 步、90 秒，超预算降级为 `partial` |
| 证据验证 | 数值一致性、指标口径、时间窗口、归因恒等式、证据覆盖率五项独立检查 |
| 可观测 | `agent_tasks` / `agent_steps` 持久化，CLI `trace` / `trace-show` 回放 |

---

## 四、快速开始

```bash
# 1. 安装依赖（Python >= 3.10）
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 2. 生成合成数据与 SQLite 数据库（固定随机种子，可复现）
python -m risklens build-data

# 3. 运行演示问题集
python -m risklens demo

# 4. 提出自己的问题
python -m risklens ask "华东地区最近三个月逾期率为什么上升？"
python -m risklens ask "各行业放款金额排名TOP5"
python -m risklens ask "哪些客户风险最高？"

# 5. 查看指标目录 / 执行轨迹
python -m risklens metrics --verbose
python -m risklens trace
python -m risklens trace-show RL-0001

# 6. 运行 Agent 行为评测
python -m risklens eval --planner rules

# 7. 失败预测与风险感知干预（详见 docs/failure_prediction.md）
python -m risklens failure-study collect     # 采集带标签的训练数据
python -m risklens failure-study train       # 训练 + 评估（PR-AUC / 校准 / 特征重要性）
python -m risklens failure-study intervene   # 四组策略对照实验
```

可选 LLM Planner（未配置时自动使用规则 Planner）：

```bash
pip install anthropic
# Windows
set ANTHROPIC_API_KEY=...
# macOS / Linux
export ANTHROPIC_API_KEY=...
python -m risklens ask "..." --planner auto   # auto / rules / llm
```

相关环境变量：`RISKLENS_LLM_MODEL`（默认 `claude-opus-5-5`）、`RISKLENS_LLM_ENABLED`（`auto` / `on` / `off`）、`RISKLENS_DB_PATH`、`RISKLENS_TRACE_DB_PATH`。

### 运行测试

```bash
python -m unittest discover -s tests -t . -v
# 或
pytest
```

当前共 **174 个测试**，覆盖指标口径、SQL 安全校验、计划器、工具执行、错误恢复、归因恒等式、证据验证、Trace、端到端链路，以及失败预测的特征装配、标签语义、泄漏检查与干预修复。

---

## 五、目录结构

```text
.
├── data/
│   ├── risklens.db              # SQLite 演示库（生成）
│   ├── agent_trace.db           # Agent 执行 Trace（生成）
│   └── raw/                     # 合成 CSV（生成）
├── docs/
│   ├── example_report.md        # 示例分析报告与图表
│   └── failure_prediction.md    # 失败预测与风险感知干预（4.1~4.5）
├── evaluation/
│   ├── datasets/                # Planning / Tool / SQL / Recovery / Answer 用例
│   ├── evaluators/              # 五类评测器
│   └── run_eval.py              # 评测入口
├── reports/                     # 自动生成的 Markdown 报告与图表
├── scripts/
│   ├── build_db.py              # 数据构建入口
│   └── run_failure_study.py     # 失败预测研究流水线
├── sql/
│   └── schema.sql               # 维表 / 事实表 / 分析视图 DDL
├── src/risklens/
│   ├── agent/                   # Planner、Executor、恢复、结论生成
│   ├── analysis/                # 统计、趋势、异常、归因、集中度、损失、验证
│   ├── data/generate.py         # 合成数据生成（含异常注入）
│   ├── failure/                 # 失败预测：特征、标签、建模、干预
│   ├── nl2sql/                  # 问题解析、SQL 生成、安全校验
│   ├── report/                  # Markdown 渲染与图表
│   ├── semantic/                # 指标目录与 Schema 注册表
│   ├── tools/                   # 10 个分析工具与注册中心
│   ├── tracing/                 # Trace 记录与 SQLite 存储
│   ├── cli.py                   # 命令行入口
│   ├── config.py                # 路径、预算与 LLM 配置
│   └── db.py                    # 只读数据库连接
└── tests/                       # 174 个单元 / 集成测试
```

---

## 六、Demo 输出示例

```text
任务：RL-0071 ｜ 状态：completed ｜ 规划器：rules
问题：华东地区最近三个月逾期率为什么上升？
计划：comprehensive_diagnosis ｜ 指标：逾期率（金额口径） ｜ 窗口：2026-08 ~ 2026-10

已验证的数据事实：
  1. 2026-08 ~ 2026-10，逾期率（金额口径）为 2.93%。（EV-0002）
  2. 近 12 个月，逾期率（金额口径）由 1.10% 变化至 3.82%（+2.72pp），整体呈上升趋势；峰值出现在 2026-10（3.82%）。（EV-0003）
  3. 变点检测显示，2026-02 相对前 3 个月基线出现上升（稳健 Z=+8.76），指标值为 2.44%。（EV-0003）
  4. 2026-10 的逾期率（金额口径）出现高于基线异常（稳健 Z=+3.89，阈值 2.2），为窗口内偏离最大的时点。（EV-0004）
  5. 行业维度上，「住宿餐饮」贡献了 65.5% 的逾期率（金额口径）变化（+0.65pp），其中风险效应 +0.48pp、结构效应 +0.07pp。（EV-0005）
  6. 客户类型上，「新客」贡献 113.0% 的变化，逾期率（金额口径）由 2.15% 升至 3.82%。（EV-0005）
  7. 从增量来源看，新增客户贡献 113.0%、存量客户贡献 -13.0%；新增客户的风险效应为 +1.11pp、结构效应为 +0.01pp。（EV-0005）
  8. 高风险客户 TOP20 合计逾期金额 ¥47.3万，其中 M3+ 长期逾期 4 户。（EV-0006）
  9. 行业集中度 HHI 为 1805（中度集中），较基期 +19 点；前三大行业占比（CR3）62.8%。（EV-0007）

基于数据的可能原因：
  1. 该行业的变化主要由客群内部风险恶化驱动（风险效应 +0.48pp），而非行业结构迁移（结构效应 +0.07pp）。
  2. 新增客群的变化以内部风险恶化为主（风险效应 +1.11pp），而不是单纯的业务规模扩张（结构效应 +0.01pp）。

需要进一步核实的业务假设：
  1. 该客群风险恶化的具体触发因素（如获客渠道下沉、收入波动、外部景气度变化）当前数据无法直接验证……
  2. 名单客户需要人工核查是否存在欺诈、失联或还款能力变化；当前排序仅基于风险暴露，不等于最终损失。

建议动作：
  1. 对「住宿餐饮」行业新客实施差异化准入，初始额度下调 20%~30%……
  2. 在获客端增加反欺诈与还款能力校验，首贷额度与期限同步收敛……
  3. 高风险客户按「金额 × 回收概率」排序，优先电催与法诉……
  4. 建立周度指标看板与阈值预警（M1+、M3+、核销率、HHI）。

证据校验：verified ｜ 覆盖率 100.0% ｜ 无法复算 claim 0/38
```

报告文件位于 `reports/analysis_*.md`，也可直接查看已生成的示例：[docs/example_report.md](docs/example_report.md)。报告包含：

- 已验证事实 / 可能原因 / 业务假设 / 建议动作四层结论
- 指标口径、分析范围与口径限制
- 趋势表、变点检测与异常诊断
- 行业 / 客户类型 / 新老客归因表与贡献图
- 行业集中度、份额迁移与高风险客户名单
- 证据验证结果、执行异常与恢复记录
- 完整分析链路、证据清单与主查询 SQL

---

## 七、技术栈

- **语言**：Python 3.10+
- **数据处理**：pandas、NumPy
- **存储**：SQLite（只读 URI + authorizer + 表白名单 + 单语句 + 行数上限）
- **统计**：自实现 MAD 稳健 Z、EWMA 控制图、变点检测、比率归因、HHI / CR3（不依赖 scipy）
- **可视化**：Matplotlib（中文衬线回退、色盲友好配色、直接标注）
- **Agent**：规则 Planner + 可选 Anthropic Messages API（JSON Schema 结构化输出）
- **工程化**：dataclass 指标目录、Tool Registry、参数化 SQL、SQLite Trace、127 个 unittest、CLI 子命令、独立评测框架

---

## 八、设计取舍与扩展

- **为什么让 LLM 只做规划、不生成 SQL？** 指标口径、SQL 模板与安全校验都在可信代码中；LLM 只负责意图识别与工具选择，输出受 JSON Schema 约束，并统一经过 `PlanValidator` 与 `validate_sql`，避免「模型编造口径 / 绕过安全边界」。
- **为什么保留规则 Planner？** 无 API Key 时系统仍可复现运行，评测与 CI 不依赖外部服务；LLM 失败时也会自动回退规则 Planner。
- **为什么不是所有错误都重试？** 安全边界、空数据与证据校验失败属于「不可重试」错误，反复尝试只会放大风险；只对临时性错误重试，并缩小查询窗口。
- **为什么不依赖 scipy？** 统计检验全部自实现，降低部署成本，也让计算过程可审计。
- **可扩展方向**：接入真实数仓（DuckDB / ClickHouse）、更多分析工具、指标血缘、告警机器人、实验序列检验（SPRT）、因果推断（DID / 合成控制）。

---

## 九、数据说明

`data/` 下所有数据均由 `src/risklens/data/generate.py` 以固定随机种子生成，仅用于方法演示，不代表任何真实机构。异常为**主动注入**，以便验证异常诊断与归因链路能够定位到正确的行业 / 客群 / 新老客维度。
