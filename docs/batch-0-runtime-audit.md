# RiskLens — Batch 0：Runtime 架构审计

## 0. 审计结论与边界

RiskLens 已经是一个**单任务、同步、由代码编排的分析 Runtime**：规则或可选 LLM 负责生成计划，Python 决定工具顺序、执行 SQL 和统计、处理恢复，并生成带证据的报告。现有规则模式可作为稳定演示基线，但**不能按生产级 Runtime 对外承诺硬截止、正确终止、语义不变恢复或并发安全**。首要工作是补执行边界和数据正确性，不是增加 Agent 数量或并行度。

- **CONFIRMED**：审计对象为当前工作区 `feature/failure-risk-study`，`HEAD` 为 `6599ac9`，审计前暂存树为 `a22192f1abe650826112bae42d9e52397f95d8a8`，另有本地生成物。核对时 GitHub 只有 `main`，也在 `6599ac9`。下文的 `failure/`、风险门控和贷款标签等是**本地稿**，不能描述成远端已发布能力。源码行号对应本地稿。
- **CONFIRMED**：已检查 `agent/` 主流程及提示契约、全部十个工具及注册/结果层、Trace 三层、全部五组数据及评测器、十三个现有测试模块、工程配置；顺着调用还检查了 `db.py`、SQL 验证、证据校验、报告和可选风险门控。仅新增本报告，没有改源码、测试、评测集或 README，也没有运行真实 LLM 请求。
- 证据标签：**CONFIRMED** = 源码或实测足以确认；**PARTIAL** = 有实现但覆盖有限；**MISSING** = 审计范围内无实现；**UNKNOWN** = 当前环境、代码或数据不足以验证。严重程度描述影响，与证据标签独立。安全问题仅做静态识别和防守建议，未尝试利用。

## 1. 当前系统架构

```text
CLI ask/demo 或 Python RiskLensAgent.ask()
  └─ AgentExecutor.run() ───────────────→ TraceRecorder → TraceStorage → SQLite Trace
       ├─ 查询分析库数据边界                   记录 task / step（同步写）
       ├─ Planner → RuleBasedPlanner / LLMPlanner → PlanValidator
       ├─ 固定工具顺序 TOOL_ORDER → ToolRegistry → BaseTool.execute()
       │    ├─ 可选：本地风险门控与增强预检（默认不启用）
       │    ├─ SQL 生成/校验 → 只读 SQLite → 指标与统计
       │    ├─ ToolResult + 内存 EvidenceStore（任务级）
       │    └─ 失败 → RecoveryManager → retry / replan / stop
       ├─ build_findings → VerifyEvidenceTool → 独立 Python 检查
       └─ 图表 / Markdown → 更新任务状态 → AgentResult

离线 evaluation：案例 JSON → 规划 / 工具选择 / SQL / 恢复 / 答案五类评分 → JSON / Markdown
```

| 核心模块 | 状态 | 源码和职责 |
| --- | --- | --- |
| 请求入口 | CONFIRMED | [cli.py:98](../src/risklens/cli.py#L98) → [orchestrator.py:55](../src/risklens/agent/orchestrator.py#L55) → [executor.py:86](../src/risklens/agent/executor.py#L86)；CLI 将 `completed` 和 `partial` 都映射为退出码 0。 |
| Planner 与 PlanValidator | CONFIRMED | [planner.py:68](../src/risklens/agent/planner.py#L68)、[planner.py:162](../src/risklens/agent/planner.py#L162)、[planner.py:236](../src/risklens/agent/planner.py#L236)、[planner.py:313](../src/risklens/agent/planner.py#L313)；LLM 产出结构化计划而不是运行工具；`auto` 在 `PlannerUnavailable` 时回落规则。 |
| 状态、调度、恢复 | PARTIAL | [state.py:99](../src/risklens/agent/state.py#L99)、[executor.py:45](../src/risklens/agent/executor.py#L45)、[executor.py:354](../src/risklens/agent/executor.py#L354)、[recovery.py:47](../src/risklens/agent/recovery.py#L47)、[retry_policy.py:31](../src/risklens/agent/retry_policy.py#L31)；固定串行路径和单次 replan 标记已实现，非通用状态机。 |
| 工具与数据库 | PARTIAL | [tools/__init__.py:52](../src/risklens/tools/__init__.py#L52)、[registry.py:24](../src/risklens/tools/registry.py#L24)、[base.py:80](../src/risklens/tools/base.py#L80)、[db.py:26](../src/risklens/db.py#L26)；有注册、调用包装和只读保护，无统一的实际契约校验与权限元数据。 |
| 结论、证据、报告 | PARTIAL | [narrative.py:77](../src/risklens/agent/narrative.py#L77)、[schemas.py:90](../src/risklens/tools/schemas.py#L90)、[validation.py:259](../src/risklens/analysis/validation.py#L259)、[markdown.py:381](../src/risklens/report/markdown.py#L381)；检查证据内部的一致性，不等于从业务请求或独立真值验证答案。 |
| Trace 与离线评测 | PARTIAL | [models.py:9](../src/risklens/tracing/models.py#L9)、[recorder.py:12](../src/risklens/tracing/recorder.py#L12)、[storage.py:66](../src/risklens/tracing/storage.py#L66)、[run_eval.py:133](../evaluation/run_eval.py#L133)；有两层事件与逐例结果，非生产级可重放存储。 |
| 可选失败预测 | PARTIAL | [orchestrator.py:38](../src/risklens/agent/orchestrator.py#L38)、[executor.py:471](../src/risklens/agent/executor.py#L471)、[failure/experiment.py:248](../src/risklens/failure/experiment.py#L248)；可以门控预检，离线注入实验不是线上稳定性证据。 |

## 2. Agent 执行时序

```text
调用者       Executor           Planner / Validator       Tool / Recovery          Trace
  │ ask          │                       │                        │                   │
  ├─────────────→│ start_task            │                        │                   ├─ running
  │              │ _data_range()        │                        │                   │
  │              ├──────────────────────→│ 规则 / LLM → 校验计划  │                   │
  │              │←──────────────────────┤                        │                   ├─ 初始计划
  │              │ 计算窗口、构造 state/context、固定 selected    │                   │
  │              │ [逐工具，逐尝试] 调用前检查预算                 │                   │
  │              │ [可选] 注入钩子 → 风险评分 → 预检 → 参数       │                   │
  │              ├───────────────────────────────────────────────→│ execute()          │
  │              │←───────────────────────────────────────────────┤ ToolResult         ├─ tool
  │              │ 失败 → decide → stop / retry / replan          │                   ├─ recovery
  │              │ build_findings → verify_evidence（非 aborted）  │                   ├─ validation
  │              │ 图表 → Markdown → 按选项写文件 → finish_task   │                   ├─ report / 终态
  │←─────────────┤ AgentResult（若链路外异常冒泡则无结果）          │                   │
```

- **CONFIRMED**：计划失败的已捕获分支单独写 `failed`；主循环中核心查询或安全拒绝置 `failed` 并跳出，辅助工具失败置 `partial` 后可继续；正常 `running → completed`，证据检查可降为 `partial/failed`。[executor.py:93-112](../src/risklens/agent/executor.py#L93-L112)、[executor.py:146-206](../src/risklens/agent/executor.py#L146-L206)
- **PARTIAL**：状态是裸字符串，`completed` 在报告完成前设置；渲染异常可把已有 `failed` 改成 `partial`，没有终态保护，也没有 `cancelled` 或独立 `timed_out`。未见默认有限计划的无限**调度**循环：`selected` 有界、单轮最多两次 retry、最多一次成功 replan，且循环前重复检查步数；但阻塞调用自身不受此保证。[executor.py:200-244](../src/risklens/agent/executor.py#L200-L244)、[executor.py:354-466](../src/risklens/agent/executor.py#L354-L466)、[executor.py:602-653](../src/risklens/agent/executor.py#L602-L653)

## 3. Tool Contract 逐项核对

**PARTIAL（公共契约）**：十个工具均声明 `name`、`description`、`input_schema`，接收 `dict` 与 `ToolContext`，签名返回 `ToolResult`。`BaseTool.execute()` 计时并把 `run()` 中的常规 `Exception` 归类，但不执行 JSON Schema、不校验结果结构，且 `tool_name` 写入、结果转换、序列化和下游消费不在同一异常保护范围。`ToolResult.execution_time` 实际是**毫秒**（字段名未标单位）；Executor 另测 Trace 的 `latency_ms`。具体权限只可从源码推断，**没有可执行的逐工具权限声明**。Registry 拒绝空名称/重复名称，`get()` 对未知工具抛异常；PlanValidator 的默认 Registry 与执行器可注入 Registry 不一定是同一个。[base.py:37-106](../src/risklens/tools/base.py#L37-L106)、[schemas.py:35](../src/risklens/tools/schemas.py#L35)、[registry.py:24-41](../src/risklens/tools/registry.py#L24-L41)、[planner.py:68-130](../src/risklens/agent/planner.py#L68-L130)

| 工具 / 描述 | 输入（必填；常用可选）→ `ToolResult.data` | 状态、错误与实际能力 |
| --- | --- | --- |
| [get_metric](../src/risklens/tools/metric_tool.py#L50) / 指标定义 | `metric_id` → `metric`、证据 ID | PARTIAL：缺字段与不存在走同一 `metric_not_found`；目录读取，不查询 DB。 |
| [query_metric](../src/risklens/tools/metric_tool.py#L83) / 指标查询 | `metric_id,start,end`；`filters,dimensions,mode` → 单值或记录、字段/行数（SQL 路径），另有 EL/集中度 Python 分支 | PARTIAL：模式枚举没执行，未知模式可落入标量 SQL；缺时间字段归为通用错误；维度约束部分手检；只读数据访问。 |
| [analyze_trend](../src/risklens/tools/trend_tool.py#L14) / 趋势变点 | `metric_id,start,end`；`filters,dimensions` → `records,summary,change_points` | PARTIAL：Schema 接受 `dimensions`，运行拒绝非空维度及 Python 指标；无行为级输入验证；只读。 |
| [detect_anomaly](../src/risklens/tools/anomaly_tool.py#L14) / 异常漂移 | `metric_id,start,end`；`filters,threshold` → `anomalies,records,out_of_control_count` | PARTIAL：`float()` 宽松转换，未统一校验有效范围与有限值；不支持的指标、空数据等仍有手工分类；只读。 |
| [attribute_risk_change](../src/risklens/tools/attribution_tool.py#L32) / 比率归因 | `metric_id,base_start,base_end,current_start,current_end`；`filters,dimensions` → 分维度归因与恒等式 | PARTIAL：手检窗口重叠、支持指标和部分维度；不合法窗口抛普通 `ValueError` 可被当成 `tool_failure` 重试；多次只读查询。 |
| [rank_risky_customers](../src/risklens/tools/customer_tool.py#L14) / 高风险名单 | `start,end`；`filters,top_n,high_risk_industries` → 实名字段之外仍有客户标识、排名与汇总 | PARTIAL：`top_n` 强转并裁剪，数组未经统一校验；空数据有专门分类；只读不等于无敏感数据。 |
| [get_concentration](../src/risklens/tools/attribution_tool.py#L195) / HHI、CR3、份额 | `start,end`；`filters,dim,base_start,base_end` → 当前/基期与集中度汇总 | PARTIAL：基期两个字段只给一个会被忽略；Schema 的 `dim` 枚举没有在公共入口执行；只读。 |
| [get_schema](../src/risklens/tools/sql_tool.py#L65) / Schema 检索 | 无必填；`table,keyword` → `tables` 含字段描述与 PII 标记 | PARTIAL：同时提供时 `table` 优先；未知目录项返回 `schema_mismatch`；读取静态目录而非探测实际 DB。 |
| [execute_sql](../src/risklens/tools/sql_tool.py#L11) / 只读 SQL | `sql`；`params,limit` → SQL、列、记录、行数 | PARTIAL：有只读/单语句/表校验及行数检查；`list()`、`int()` 宽松转型；已注册，但标准计划明确不开放，Executor 分支也没有填入有效 SQL。 |
| [verify_evidence](../src/risklens/tools/evidence_tool.py#L9) / 证据校验 | Schema 无必填；`findings,plan` → `checks,status,evidence_coverage,unsupported_claims` 等 | PARTIAL：参数有空值兜底、对象内部无强校验；`partial` 仍返回 `success=True`；独立在收尾运行，不经 `_run_tool()`。 |

## 4. 优先级问题清单与修复方案（仅提案）

| ID | 级别 / 证据 | 问题、影响和代码位置 | 具体修复方案 |
| --- | --- | --- | --- |
| R01 | P0 · CONFIRMED | **90 秒是准入检查，不是硬截止。** `AgentState` 在规划后才起钟，`_run_tool()` 同步调用，最后一个工具超时后也不一定再有检查；`_verify()`、绘图/写报告不经预算。LLM 单请求 timeout + SDK retry 也不消耗同一个 deadline。`query_df()` 无 SQL 执行取消，行数限制发生在 DataFrame 已读取之后。[executor.py:93-149](../src/risklens/agent/executor.py#L93-L149)、[_run_tool](../src/risklens/agent/executor.py#L354)、[_verify](../src/risklens/agent/executor.py#L679)、[state.py:123](../src/risklens/agent/state.py#L123)、[retry_policy.py:40](../src/risklens/agent/retry_policy.py#L40)、[db.py:54](../src/risklens/db.py#L54)、[planner.py:285](../src/risklens/agent/planner.py#L285) | 请求入口建立 monotonic deadline；规划/每次尝试/SQLite/验证/输出都使用剩余预算；SQLite 配合可取消查询；对不可协作的同步调用使用可终止隔离，不能只等待线程超时后让工作继续。 |
| R02 | P0 · CONFIRMED | **异常可留下 `running` 或把失败写成部分成功。** `_data_range()` 在 `start_task()` 后、`try` 外；窗口计算、registry lookup、钩子、`_bundle()`、写文件与 Trace 失败均可冒泡；无统一 `finally`。报告渲染异常直接置 `partial`，可覆盖 `failed`；CLI 对 `partial` 返回 0。[executor.py:93-116](../src/risklens/agent/executor.py#L93-L116)、[executor.py:192-245](../src/risklens/agent/executor.py#L192-L245)、[executor.py:374-388](../src/risklens/agent/executor.py#L374-L388)、[cli.py:119](../src/risklens/cli.py#L119) | 加终态枚举与显式转换；请求边界统一转换异常、尽力结束 Trace，保持原始原因；分开执行、校验、报告投递状态，报告错误不可覆盖硬失败。 |
| R03 | P0 · CONFIRMED（仅本地稿、显式启用） | **模型包反序列化信任边界。** 调用者提供的 `risk_model` 进入 `ModelRiskGate.from_file()`，JSON 外壳内仍是可执行反序列化的 pickle；默认不传模型时不走此路径。不可信模型文件不能加载。[orchestrator.py:30-46](../src/risklens/agent/orchestrator.py#L30-L46)、[intervention.py:177](../src/risklens/failure/intervention.py#L177)、[intervention.py:237](../src/risklens/failure/intervention.py#L237)、[modeling.py:436](../src/risklens/failure/modeling.py#L436) | 把发布/启用作为门禁：版本化纯数据模型格式，校验格式、大小、模型类型与特征顺序，拒绝旧格式；禁止兼容回落到 pickle。 |
| R04 | P0 · CONFIRMED | **恢复可能答错问题。** timeout/query_error 的 retry 会缩短日期；replan 可替换指标、剔除过滤/维度或改变任务类型，仍沿用旧 `selected`、已成功结果及证据；窗口和 Trace 不一定反映同一版本。本地预检也可丢过滤、改窗口或退为标量，而不标记结果语义变化。例：带区域过滤的任务不能把全局查询当等价成功。[recovery.py:98-115](../src/risklens/agent/recovery.py#L98-L115)、[executor.py:146](../src/risklens/agent/executor.py#L146)、[executor.py:452-464](../src/risklens/agent/executor.py#L452-L464)、[executor.py:602-651](../src/risklens/agent/executor.py#L602-L651)、[intervention.py:504](../src/risklens/failure/intervention.py#L504)、[intervention.py:636](../src/risklens/failure/intervention.py#L636) | 固化原始问题契约（指标、对象、过滤、窗口、粒度、Top-N）；自动重试仅限语义等价操作；改变范围须显式降级披露或待确认；replan 后重建队列并按计划版本废弃过期结果/证据。 |
| R05 | P0 · CONFIRMED | **证据验证内部异常可能放行。** `BaseTool` 异常返回默认空 `data`；`_verify()` 把它写入 `state.validation` 并记错，`run()` 的真值判断不会把它置 `failed`。正常校验失败也未阻止报告渲染“已验证的数据事实”；校验主要与同一证据对象对账，不能保证业务口径匹配请求。[_verify](../src/risklens/agent/executor.py#L679)、[executor.py:196-206](../src/risklens/agent/executor.py#L196-L206)、[schemas.py:35](../src/risklens/tools/schemas.py#L35)、[validation.py:64](../src/risklens/analysis/validation.py#L64)、[markdown.py:467](../src/risklens/report/markdown.py#L467) | 将校验器出错、校验不通过、没有证据和通过分开；校验不通过不得发布 verified claim，以明确状态输出诊断信息；用独立结果样例校验输入意图及输出数字。 |
| R06 | P1 · CONFIRMED | **Schema 声明不等于强制契约。** `BaseTool.execute()` 既不检查必填/拒绝多余字段，也不检查类型与输出；`PlanValidator` 对某些容器和日期只做局部检查；运行时缺失工具或无效结果能脱离统一错误分类。[base.py:80](../src/risklens/tools/base.py#L80)、[planner.py:53-153](../src/risklens/agent/planner.py#L53-L153)、[state.py:54](../src/risklens/agent/state.py#L54)、[executor.py:386](../src/risklens/agent/executor.py#L386) | 使用同一 Registry 注册和验证；在副作用前集中做严格输入/输出校验；对 `invalid_arguments`、`tool_not_found`、`invalid_result` 建不可重试类型；定义相互依赖参数的校验。 |
| R07 | P1 · PARTIAL | **重试计数和错误分类部分可靠。** 正常 `attempt=1/2` 可 retry、`3` 停止，即初次 + 两次；replan 后 `attempt=1`，不是单逻辑工具最多三次的全局保证；没有 backoff/jitter。`permission_denied`、`empty_data` 和验证失败明确不重试，但通用 `ValueError` 与工具编程错误可落入 `tool_failure` 重试；SQLite 拒绝若只包装成 `DatabaseError`，分类可能成为 `query_error`。`RetryPolicy` 类型集合和 `RecoveryManager` 分支口径有差异（如 `sql_syntax`）。[retry_policy.py:9-57](../src/risklens/agent/retry_policy.py#L9-L57)、[base.py:37-67](../src/risklens/tools/base.py#L37-L67)、[recovery.py:51-135](../src/risklens/agent/recovery.py#L51-L135)、[executor.py:420-464](../src/risklens/agent/executor.py#L420-L464) | 合并错误→动作表；权限拒绝端到端保留机器码；分别记逻辑尝试、重规划版本和重试次数；仅明确瞬时错误才重试并受 deadline 约束。 |
| R08 | P1 · MISSING | **无显式幂等契约。** 主工具查询本身只读，不能据此称任务幂等；重复运行创建新 Trace、再查询、再绘图/写报告；工具 context 没有 idempotency key 或去重规则。Registry 若扩展有副作用的工具，默认重试无幂等判断。[schemas.py:152](../src/risklens/tools/schemas.py#L152)、[executor.py:213-244](../src/risklens/agent/executor.py#L213-L244)、[executor.py:452](../src/risklens/agent/executor.py#L452)、[recorder.py:29](../src/risklens/tracing/recorder.py#L29) | 契约声明只读/副作用和重试等级；为需要去重的操作建立请求键、执行记录和原子发布语义；测试同键重复和不同键并行。 |
| R09 | P1 · CONFIRMED | **共享实例与 Trace 并发不安全。** SQLite connection 默认线程亲和；不同连接 `SELECT MAX` 等价的读后分配 `task_id`（实际为字符串倒序取首条）与插入分离，可能撞主键；`step_id` 用 `COUNT+1` 且无唯一约束，不同写入者可重复。`RL-9999` 后字符串排序也不再等于数字排序。Executor 持有任务窗口、Planner 持有最近状态；研究采集全局替换 `ToolContext.__init__`，不能在并发请求下安全使用。[storage.py:69-118](../src/risklens/tracing/storage.py#L69-L118)、[storage.py:177-232](../src/risklens/tracing/storage.py#L177-L232)、[executor.py:80-96](../src/risklens/agent/executor.py#L80-L96)、[planner.py:316](../src/risklens/agent/planner.py#L316)、[collector.py:302](../src/risklens/failure/collector.py#L302) | 任务数据归请求所有；用数据库分配或 UUID + 唯一约束；每线程/任务连接或专用 writer；选择 WAL/忙等待策略并验证多连接；注入钩子显式传入而非全局 patch。 |
| R10 | P1 · PARTIAL | **SQL 权限边界不完整。** 主 SQL 工具有参数化、只读 URI、authorizer 和表校验；但 authorizer 按动作类别放行读取，不执行列级权限；语义层的 `pii`/`ALLOWED_COLUMNS` 不是授权策略。本地预检直接建立只读连接，不复用主 SQL 校验与 authorizer；探针数量配置未贯穿探针循环。[validator.py:44](../src/risklens/nl2sql/validator.py#L44)、[db.py:26-42](../src/risklens/db.py#L26-L42)、[schema.py:152](../src/risklens/semantic/schema.py#L152)、[intervention.py:315](../src/risklens/failure/intervention.py#L315)、[intervention.py:590](../src/risklens/failure/intervention.py#L590)、[intervention.py:659](../src/risklens/failure/intervention.py#L659) | 统一只读执行入口与权限决策，明确工具和数据权限、字段策略、查询资源上限；对预检和正常调用使用相同保护，不将只读当作最小权限。 |
| R11 | P1 · CONFIRMED | **产物命名、写入与预算互相独立。** 报告文件名按秒 + task type，图表按秒 + 类型，可覆盖同期任务；`latest_analysis` 非原子；`write_report=False` 仍绘图和可写图表。`serve` 入口引用的 `risklens.web.server` 在工作区未找到，不能把它算成服务化部署。[executor.py:208-230](../src/risklens/agent/executor.py#L208-L230)、[_render_charts](../src/risklens/agent/executor.py#L718)、[cli.py:236](../src/risklens/cli.py#L236) | 按 task/run ID 隔离文件；关闭产物时不写文件；原子发布 latest，或移除并发写路径；服务入口做声明与打包 smoke test。 |
| R12 | P2 · PARTIAL | **Trace 可查看，不可保证重跑等价。** 记录 question、初始 plan、步骤输入、输出摘要、错误文本、毫秒与 attempt；只有成功产出证据时可能带首条 SQL/参数，验证输入仅计数；replan 未持续记录计划版本，`retried` 可能只是建议，真正是否重试要看其后的 tool 事件。未存全量 Evidence/环境快照/数据版本。`trace-show` 读并打印，不重新执行。[executor.py:391-449](../src/risklens/agent/executor.py#L391-L449)、[executor.py:692-704](../src/risklens/agent/executor.py#L692-L704)、[storage.py:254](../src/risklens/tracing/storage.py#L254)、[cli.py:189](../src/risklens/cli.py#L189) | 事件含 plan ID/revision、逻辑操作 ID 与 attempt、决策/实际动作、错误码、DB/目录版本及证据引用；定义脱敏事件回放与固定快照重算两种能力。 |
| R13 | P2 · CONFIRMED | **Trace 降级只覆盖初始化，资源所有权不明。** `TraceRecorder.__init__` 失败变 no-op，运行中的写入、读取、commit 未兜底；每步同步 I/O；外键声明没有显式开启；有 `close()` 但 CLI/Agent 路径不普遍显式关闭，分析库 `readonly_cursor` 则会关闭。[recorder.py:18-98](../src/risklens/tracing/recorder.py#L18-L98)、[storage.py:69-77](../src/risklens/tracing/storage.py#L69-L77)、[storage.py:207-232](../src/risklens/tracing/storage.py#L207-L232)、[cli.py:98](../src/risklens/cli.py#L98)、[db.py:45](../src/risklens/db.py#L45) | 区分必须审计与可尽力记录场景；可降级故障不吞主结果且上报指标；明确 recorder 由谁关闭、失败回滚与 retention；Batch 1 先保证异常不丢主结果，Batch 3 补持久层。 |
| R14 | P2 · PARTIAL | **评测是离线 smoke，不是上线门禁。** SQL 检查形状和安全静态拒绝，答案多数只查关键词和证据自洽，恢复不执行真实工具；`no_retry` 检查恒 true，无法验证调用次数。评测失败未驱动非零退出，默认写共享最新报告；无原始运行轨迹或独立预期值。[recovery evaluator:17-46](../evaluation/evaluators/recovery.py#L17-L46)、[sql_accuracy.py:36-90](../evaluation/evaluators/sql_accuracy.py#L36-L90)、[answer_quality.py:45-109](../evaluation/evaluators/answer_quality.py#L45-L109)、[run_eval.py:172-206](../evaluation/run_eval.py#L172-L206) | 分离 grader 与基础设施错误；固定临时库，负向/黄金输出检验评分器；增加全链路故障注入与独立数据真值，输出失败时非零退出。 |
| R15 | P2 · CONFIRMED（仅本地稿） | **失败研究指标不宜宣传为线上效果。** 采集与干预默认都走 `build_workload`，CLI 的 240 题实验没有强制独立于训练题；注入机制与任务属性有关，且可以从输入缺陷中学习识别。步骤级和任务级目标在同一逐步样本表评估，不等于任务开始时预测。`probe_count` 用 precheck 行的缺陷字段是否存在做累加，而非真实 SQL 次数；预检仅在参数修改时记行。 [collector.py:107](../src/risklens/failure/collector.py#L107)、[modeling.py:348](../src/risklens/failure/modeling.py#L348)、[experiment.py:220](../src/risklens/failure/experiment.py#L220)、[experiment.py:248](../src/risklens/failure/experiment.py#L248)、[executor.py:549](../src/risklens/agent/executor.py#L549) | 用独立任务/模板/时间切分和真实 Trace 验证；冻结阈值；按尝试和任务分别定义时点、样本与分母；在 DB 执行入口计真实探针与时延，不用事件个数代替计算成本。 |
| R16 | P2 · PARTIAL | **配置和敏感信息治理不足。** 密钥从环境读取，Trace / Markdown 可写入用户问题、SQL 绑定值、错误和客户标识；缺少中央脱敏与结构化日志，`.gitignore` 不含通用 `.env`/凭据约定或通用生成 JSON 规则。审计未判断外部部署的权限/密钥轮换，也不声称仓库含真实密钥。[config.py:13-47](../src/risklens/config.py#L13-L47)、[planner.py:245-265](../src/risklens/agent/planner.py#L245-L265)、[db.py:65](../src/risklens/db.py#L65)、[markdown.py:188](../src/risklens/report/markdown.py#L188)、[.gitignore](../.gitignore) | schema 化配置与启动时校验、明确用户数据出站边界；按字段脱敏、限制报告保留和访问；增加提交 Secret 扫描与忽略规则。生产认证/留存仍需部署证据。 |
| R17 | P2 · PARTIAL | **工程门禁与环境可复现性不全。** 声明 Python ≥3.10，依赖浮动下限，无 lock；`dev` 有 pytest/Ruff，但可选 LLM 和本地研究 ML 模型依赖未分组锁定；本地未发现 Docker、GitHub Actions 或 mypy/pyright 配置。测试部分依赖预先生成的 DB，且缺 DB 时部分 skip、贷款标签测试直接用真实本地路径。[pyproject.toml](../pyproject.toml)、[requirements.txt](../requirements.txt)、[test_pipeline.py:16](../tests/test_pipeline.py#L16)、[test_label.py:32](../tests/test_label.py#L32) | 区分 core/dev/llm/ml 依赖并提供可重复解析的环境；CI 先建临时演示库，运行测试和 lint，逐步接入类型检查；Docker 放到 Runtime 合约稳定后验证。 |
| R18 | P3 · PARTIAL | **工具扩展和资源优化仍受硬编码限制。** 注册新工具不等于可以调度；还要更新 `PLANNER_TOOLS`、`TOOL_ORDER`、`_arguments_for()`。一步里可能包含多条 SQL，Trace 用同一耗时概括；没有队列背压、任务级资源指标或性能 SLO 实测。[prompts.py:39-74](../src/risklens/agent/prompts.py#L39-L74)、[executor.py:45](../src/risklens/agent/executor.py#L45)、[executor.py:273](../src/risklens/agent/executor.py#L273)、[attribution_tool.py:77-89](../src/risklens/tools/attribution_tool.py#L77-L89) | 将工具依赖和能力声明结构化；有真实延迟/负载基线后再做缓存、背压与必要的并行，保持任务隔离。 |

**UNKNOWN**：未验证真实 LLM 服务可用性、生产并发容量、崩溃恢复、线上数据授权/密钥轮换、Docker 跨平台构建和最低 Python 版本运行结果。上表静态结论不等于已经做过压力测试或生产安全验证。

## 5. Evaluation：50 条用例验证了什么

**CONFIRMED**：数据文件各 10 条，共 50 个唯一 ID。除恢复组外，其余 40 条问题记录仅 22 个不同的原样问题文本；所以 50 是**断言用例数**，不是 50 个独立端到端任务。未清洗或删减任何用例。规则模式下同一个本地数据库可复跑；当前分数只是对此快照/数据的点估计。

| 评测组 | 输入 → 实际核验 | 状态 / 缺口 |
| --- | --- | --- |
| Planning / 10 | [案例](../evaluation/datasets/planning_cases.json)中 question、expected → 任务类型与指标必查；2 条检查过滤子集；评分器支持维度子集，但这组实际不提供该字段。[实现](../evaluation/evaluators/planning.py#L15) | PARTIAL：无实际月份断言、无额外条件排除、基本无坏计划/外部服务错误用例。 |
| Tool Selection / 10 | [案例](../evaluation/datasets/tool_selection_cases.json)中 required/forbidden → 比较 Planner 输出的工具集合，再算 F1。[实现](../evaluation/evaluators/tool_selection.py#L28) | PARTIAL：不执行工具也不验证工具顺序/参数；额外但未禁止工具可同时使通过率满分、F1 低于满分。 |
| SQL / 10 | [案例](../evaluation/datasets/sql_cases.json)中 9 条生成与执行 + 1 条静态安全拒绝 → 表、列、行数、SQL 片段、参数或异常类别。[实现](../evaluation/evaluators/sql_accuracy.py#L15) | PARTIAL：检查真实 SQL 输出形状，未核对独立数值真值；`SQL-002` 测 parser/generator 的 `LIMIT 5`，不是 `AgentExecutor`（其构参不传 `QuerySpec.top_n`）；安全例不经过工具/恢复整链。 |
| Recovery / 10 | [案例](../evaluation/datasets/recovery_cases.json)中 `error_type,attempt,arguments` → `RecoveryManager.decide()` 的动作，及一个起始月份改变。[实现](../evaluation/evaluators/recovery.py#L11) | PARTIAL：REC-001/007/008 等能确定性重现策略决策；没让工具真的超时，未执行 retry/replan，也未数实际尝试。 |
| Answer Quality / 10 | [案例](../evaluation/datasets/answer_cases.json)中自然语言问题 → 真正运行 `Agent.ask`，检查 `completed`、任务类型、覆盖率、不支持 claim 比率、关键词与部分结论类别。[实现](../evaluation/evaluators/answer_quality.py#L12) | PARTIAL：10 条都期望成功；没有真实超时、权限拒绝、全部失败、并发、同键重复、输出错误但证据自洽等负例；异常时计失败，但延迟均值排除该样本，缺独立正确答案和完整 Trace。 |

**CONFIRMED（本轮独立复跑）**：调用 `evaluation.run_eval.run_all(planner='rules', verbose=False)`，只在实验进程内把报告目录以及 Answer Quality 的图表输出重定向到临时目录；从 `cases[].passed` 重算五组各 **10/10**，总计 **50 通过、0 失败**。Answer Quality 为 10/10 `completed`、131 个 claim、0 个无法复算，工具选择均值 F1 **0.821**；观测的回答均值约 **950 ms**，该次与测试/检查并行，且包含报告渲染等成本，不作延迟 SLO 对比。不调用真实 LLM。

**PARTIAL（与 README 对账）**：[README:15-16](../README.md#L15-L16) 的五类 50 条通过在上述条件下成立，不能扩大为 50 个端到端任务或所有失败路径通过。本地 README 同时写 174 和 127 项；实测为 165（unittest）/176（pytest）。[README:119-122](../README.md#L119-L122) 的 24 步 / 90 秒是调用前软限制，回放是浏览，不是恢复执行。失败预测宣传数字本轮未重跑；其部署与泛化证据仍 **UNKNOWN**，见 R15。README 不改。

## 6. 测试基线与覆盖盘点

**CONFIRMED**：Windows 11 10.0.22621 / Git Bash，Python 3.14.7，SQLite 3.50.4，pytest 9.1.1，Ruff 0.17.6，pandas 3.1.0，NumPy 2.5.3，matplotlib 3.11.2。使用现有本地演示分析库，`RISKLENS_LLM_ENABLED=off`、`MPLBACKEND=Agg`、`PYTHONIOENCODING=utf-8`，测试 Trace 路径指向临时文件。部分现有测试即使 `write_report=False` 仍可生成忽略中的本地图表，不把这些图表算作本次交付。没有清洗数据、重建分析库、改规则来凑通过数。未验证无本地 DB 的干净克隆与其他 Python 版本。

| 实际命令 | 退出码 | 通过 / 失败 / 跳过 | 失败原因 / 限制 |
| --- | ---: | --- | --- |
| `python -m unittest discover -s tests -t . -v` | 0 | 165 / 0 / 0 | 9.192 秒。仅发现 unittest 用例。 |
| `pytest` | 127 | — / — / — | 当前 Shell 的 PATH 无可执行入口；不是测试失败或跳过。 |
| `python -m pytest` | 0 | 176 / 0 / 0 | 9.34 秒。包括 11 个 pytest 函数式贷款标签测试。 |
| `ruff check . --no-cache` | 127 | 不适用 | Shell 的 PATH 无可执行入口。`--no-cache` 不更改检查规则。 |
| `python -m ruff check . --no-cache` | 1 | 不适用；**139 条诊断** | 未修改或自动修复。主要为 UP045 42 条、UP006 34 条、UP035 17 条、RUF012 11 条，其余 35 条；这不是 139 个单元测试失败。 |

**CONFIRMED（逐模块核对）**：

| 模块 | pytest 项数 | 当前断言 |
| --- | ---: | --- |
| [test_attribution.py](../tests/test_attribution.py) | 8 | 归因恒等式、风险/结构方向、客户聚合、HHI/CR3 与处置标签。 |
| [test_failure.py](../tests/test_failure.py) | 38 | SQL 预览、历史/静态特征、标签边界、模拟注入、参数修复、门控回退与模型包、分组/编码；非真实超时或统计独立的干预验证。 |
| [test_label.py](../tests/test_label.py) | 11 | 贷款级 MOB1–12 标签、资格与计数。本地数据快照相关，非 Agent 终态覆盖。 |
| [test_loss.py](../tests/test_loss.py) | 5 | 预期损失结构及 PD/LGD/EAD 等估算与过滤。 |
| [test_metrics.py](../tests/test_metrics.py) | 14 | 指标定义、口径、维度与 Schema 目录。 |
| [test_nl2sql.py](../tests/test_nl2sql.py) | 23 | 解析、参数化、SQL 构造和静态安全拒绝。 |
| [test_pipeline.py](../tests/test_pipeline.py) | 17 | 规则模式业务端到端、结论、证据、Trace、报告与不支持的意图不是实验任务；不是故障终止压力测试。 |
| [test_planner.py](../tests/test_planner.py) | 16 | 规则路由、白名单拒绝、结构化 Schema、禁用/回退；未发线上请求。 |
| [test_recovery.py](../tests/test_recovery.py) | 11 | 风险错误→动作、次数边界和软预算谓词；未驱动阻塞工具或 replan 后的真实队列。 |
| [test_statistics.py](../tests/test_statistics.py) | 4 | 统计辅助函数。 |
| [test_tools.py](../tests/test_tools.py) | 18 | 注册、工具输出、证据与若干拒绝/错误分支；未穷举 JSON Schema 负向契约。 |
| [test_tracing.py](../tests/test_tracing.py) | 4 | 临时库生命周期、串行自增、统计与错误步骤；无并发写入或连接故障。 |
| [test_validation.py](../tests/test_validation.py) | 7 | 指标口径、窗口、数值/证据等验证，未覆盖验证器抛出异常后的终态。 |

**MISSING（负向覆盖）**：真实阻塞工具/SQL 的 deadline 与取消、Executor 中权限拒绝零重试的端到端调用计数、比较 replan 前后的业务意图和 evidence 版本、并发 Trace 分配、重复请求幂等、运行中存储失效。现有单元用例的 `timeout` 动作测试不能替代上述行为验证。**PARTIAL（工程配置）**：有打包入口、语言版本声明、测试和 Ruff 参数；无可验证的 CI/Docker/严格类型门禁和锁文件，暂不能称“干净环境一键复现”。

## 7. JD 能力映射

未提供岗位原文；按本任务列出的生产级 Agent 工程能力做映射，不把下表当招聘方原话。

| 能力 | 证据状态 | 当前可展示 | 不能承诺 |
| --- | --- | --- | --- |
| Agent Runtime / 状态编排 | PARTIAL | [固定顺序、规则/模型计划、恢复路径](../src/risklens/agent/executor.py#L146) | 硬期限、有类型状态机、可取消及所有异常可靠终止。 |
| 工具工程 / 安全边界 | PARTIAL | [Registry、工具包装](../src/risklens/tools/base.py#L70)与[只读 SQLite](../src/risklens/db.py#L26) | 真正运行时 Schema 校验、执行级授权、敏感字段隔离。 |
| 可靠性 / 纠错 | PARTIAL | [错误分类和受限恢复](../src/risklens/agent/recovery.py#L47) | 稳定的失败语义、幂等和预算覆盖阻塞工作。 |
| 可观测 / 可复盘 | PARTIAL | [SQLite Task/Step](../src/risklens/tracing/storage.py#L12)、CLI 事件查看 | 完整可重放轨迹、跨线程安全与生产可观测性。 |
| 自动化验证 / Benchmark | PARTIAL | [五类本地评测](../evaluation/run_eval.py#L33)和实测基线 | 独立真值、真实负向/压力测试、可靠 CI 门禁。 |
| 服务化与工程交付 | MISSING | 只有本地 CLI 与可安装包入口；有工程基础 | 未看到可构建容器、可运行服务入口、工作流或部署证据。 |
| LLM 在线可用性与生产吞吐 | UNKNOWN | 源码有可选规划路径，本轮为离线基线 | 无本轮线上调用、吞吐/排队/失败恢复数据。 |

## 8. Batch 1–5：实施顺序和验收

下面均为后续提案；**Batch 0 不实施**。Batch 1 先建立安全、期限和终止边界，否则后续契约与评测无法证明运行时可靠。

| 批次 | 顺序与范围 | 验收标准 |
| --- | --- | --- |
| **1：Runtime 安全与终态** | R01–R05；先封不安全模型加载，建立共享 deadline、统一异常收尾、失败即阻止可信报告；先禁止未披露的语义改变。 | 测试覆盖规划前失败、工具阻塞、校验异常、报告写入失败：每任务有唯一终态，超时在配置限额与平台测量误差内退出、无继续执行的工作；权限拒绝不重试，不可信模型格式 fail closed；业务范围不被悄悄扩大。 |
| **2：工具契约与恢复策略** | R06–R08、R10；输入/输出 schema、权限与副作用声明，合并错误策略与实际尝试计数，重规划版本与语义保护。 | 缺失/多余/错类型/未注册参数在执行前被拒绝；指定错误码、重试次数和无副作用由集成断言验证；过滤、窗口、指标及粒度变化显式标注；同键不重复副作用。 |
| **3：Trace、并发与产物** | R09、R11–R13、R16 的 Trace/报告部分；隔离上下文、ID 分配、writer 生命周期、脱敏与产物路径。 | 多线程及多连接测试：无 ID 重复/串任务/同秒覆盖；故障注入可区分 Trace 与业务故障，连接释放；单任务事件能按版本回看并在明确的数据快照上重算。 |
| **4：Benchmark 与 CI** | R14–R15、R17 的测试门禁；固定独立真值和故障用例，训练/干预按模板或时间切分，补 CI。 | 干净 checkout 从固定种子在临时库执行；保留旧测试，新增实际 timeout/retry/replan、权限、并发、重复调用与错误答案用例；坏结果使 CI 非零；按任务和步骤分别报分母，比较策略用独立验证集和实测额外查询数。 |
| **5：部署、治理与性能** | R16–R18；打包/容器、配置及运行权限、结构化日志、压测和容量治理。 | 容器无密钥可用规则模式 smoke；敏感字段不进入日志/工件；通过明确并发负载测量 p50/p95/p99、超时和重试率，发布上线边界与回滚方式；不以演示通过率充当 SLO。 |

### Batch 1 精确文件级任务（尚未开始）

1. **[failure/intervention.py](../src/risklens/failure/intervention.py)、[failure/modeling.py](../src/risklens/failure/modeling.py)、[agent/orchestrator.py](../src/risklens/agent/orchestrator.py)**：禁止旧反序列化入口，定义版本化非执行模型制品边界；缺少可安全读取的制品时关闭可选门控并保持规则链路。加载非法、超大和旧格式必须被拒绝并有明确错误，不自动回落旧加载器。
2. **[agent/state.py](../src/risklens/agent/state.py)、[agent/retry_policy.py](../src/risklens/agent/retry_policy.py)、[config.py](../src/risklens/config.py)**：定义任务终态、合法转换和共享 monotonic deadline，单步预算取配置与剩余时间的最小值；用注入时钟测边界，不要求测试真实等待 90 秒。
3. **[agent/executor.py](../src/risklens/agent/executor.py)、[agent/planner.py](../src/risklens/agent/planner.py)、[db.py](../src/risklens/db.py)**：入口到收尾贯穿预算；独立包住初始化、规划、工具、验证、产物阶段；消费取消结果并验证无残余工作；SQLite 有取消边界，Planner 网络 timeout/retry 获得剩余预算。先保留当前工具业务算法，不引入并行调度。
4. **[agent/recovery.py](../src/risklens/agent/recovery.py)、[agent/executor.py](../src/risklens/agent/executor.py)、[report/markdown.py](../src/risklens/report/markdown.py)**：对改变业务范围的隐式 fallback 先拒绝或显式标为非等价；只有验证通过的事实能进入“已验证”区；独立记录报告失败，不覆盖任务硬失败。完整 replan 队列治理安排 Batch 2。
5. **[tracing/recorder.py](../src/risklens/tracing/recorder.py)**：异常路径尽力记录终态，Trace 写入错误不得覆盖主业务异常；持久层 ID、队列和迁移留到 Batch 3。
6. **拟新增 `tests/test_runtime_termination.py`，拟扩展 [tests/test_failure.py](../tests/test_failure.py)**：临时库、可控时钟和替身工具；断言各阶段异常的统一返回、单写终态、期限/取消、验证出错不可报告成功、安全制品加载；禁用外部 LLM。先确保当前 176 项 pytest 基线不退化，再验 Batch 1 新用例。
