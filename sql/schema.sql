-- ============================================================
-- RiskLens 业务数仓 Schema（消费金融 / 信贷风控场景）
-- 分层：维表 dim_* / 事实表 fact_* / 分析视图 v_*
-- ============================================================

DROP VIEW  IF EXISTS v_loss_month;
DROP VIEW  IF EXISTS v_loan_risk;
DROP VIEW  IF EXISTS v_loan;
DROP TABLE IF EXISTS fact_loss_event;
DROP TABLE IF EXISTS fact_risk_snapshot;
DROP TABLE IF EXISTS fact_loan;
DROP TABLE IF EXISTS dim_customer;

-- ------------------------------------------------------------
-- 客户维表
-- ------------------------------------------------------------
CREATE TABLE dim_customer (
    customer_id   TEXT PRIMARY KEY,
    industry      TEXT NOT NULL,   -- 制造业 / 批发零售 / 住宿餐饮 / 交通运输 / 信息技术 / 房地产建筑
    region        TEXT NOT NULL,   -- 华东 / 华南 / 华北 / 华中 / 西部
    channel       TEXT NOT NULL,   -- 线上 / 线下 / 合作渠道
    credit_rating TEXT NOT NULL,   -- A / B / C / D
    register_date TEXT NOT NULL
);

-- ------------------------------------------------------------
-- 放款事实表（贷款粒度）
-- ------------------------------------------------------------
CREATE TABLE fact_loan (
    loan_id       TEXT PRIMARY KEY,
    customer_id   TEXT NOT NULL,
    customer_type TEXT NOT NULL,   -- 新客 / 老客 / 复贷（放款时点口径）
    loan_date     TEXT NOT NULL,   -- YYYY-MM-DD
    amount        REAL NOT NULL,   -- 放款金额（元）
    term_months   INTEGER NOT NULL, -- 期限（月）
    rate          REAL NOT NULL,    -- 年化利率
    product       TEXT NOT NULL,    -- 信用贷 / 消费分期 / 抵押贷
    status        TEXT NOT NULL     -- 正常 / 逾期 / 结清 / 核销
);

-- ------------------------------------------------------------
-- 风险快照事实表（贷款 × 月份粒度，月末快照）
-- ------------------------------------------------------------
CREATE TABLE fact_risk_snapshot (
    snapshot_month TEXT NOT NULL,  -- YYYY-MM，月末快照所属月份
    loan_id        TEXT NOT NULL,
    mob            INTEGER NOT NULL, -- 放款所在月份为 MOB0，之后每月递增
    due_amount     REAL NOT NULL,  -- 当期应还金额
    overdue_amount REAL NOT NULL,  -- 当期逾期金额
    overdue_days   INTEGER NOT NULL,
    risk_stage     TEXT NOT NULL,  -- M0 / M1 / M2 / M3 / M3+
    balance        REAL NOT NULL,  -- 在贷余额（EAD）
    PRIMARY KEY (snapshot_month, loan_id),
    CHECK (mob >= 0)
);

-- ------------------------------------------------------------
-- 损失事件事实表（核销 / 核销后回收）
-- ------------------------------------------------------------
CREATE TABLE fact_loss_event (
    event_id    TEXT PRIMARY KEY,
    loan_id     TEXT NOT NULL,
    event_month TEXT NOT NULL,     -- YYYY-MM
    event_type  TEXT NOT NULL,     -- 核销 / 回收
    amount      REAL NOT NULL      -- 核销金额或回收金额
);

CREATE INDEX idx_loan_customer ON fact_loan(customer_id);
CREATE INDEX idx_loan_date     ON fact_loan(loan_date);
CREATE INDEX idx_snapshot_m    ON fact_risk_snapshot(snapshot_month);
CREATE INDEX idx_loss_month    ON fact_loss_event(event_month);

-- ------------------------------------------------------------
-- 分析视图：放款明细（贷款粒度 + 客户属性）
-- ------------------------------------------------------------
CREATE VIEW v_loan AS
SELECT
    l.loan_id,
    l.customer_id,
    l.customer_type,
    l.loan_date,
    substr(l.loan_date, 1, 7) AS loan_month,
    l.amount,
    l.term_months,
    l.rate,
    l.product,
    l.status,
    c.industry,
    c.region,
    c.channel,
    c.credit_rating
FROM fact_loan l
JOIN dim_customer c ON c.customer_id = l.customer_id;

-- ------------------------------------------------------------
-- 分析视图：风险快照明细（快照粒度 + 客户属性）
-- ------------------------------------------------------------
CREATE VIEW v_loan_risk AS
SELECT
    s.snapshot_month,
    s.loan_id,
    s.mob,
    l.customer_id,
    l.customer_type,
    l.loan_date,
    l.amount,
    l.term_months,
    l.rate,
    s.due_amount,
    s.overdue_amount,
    s.overdue_days,
    s.risk_stage,
    s.balance,
    c.industry,
    c.region,
    c.channel,
    c.credit_rating
FROM fact_risk_snapshot s
JOIN fact_loan l       ON l.loan_id = s.loan_id
JOIN dim_customer c    ON c.customer_id = l.customer_id;

-- ------------------------------------------------------------
-- 分析视图：月度损失与运营（余额 + 利息收入 + 核销 + 回收）
-- 维度与 v_loan_risk 对齐，支持地区 / 行业 / 客户类型 / 渠道 / 评级下钻
-- ------------------------------------------------------------
CREATE VIEW v_loss_month AS
WITH balance AS (
    SELECT
        s.snapshot_month AS month,
        c.region,
        c.industry,
        l.customer_type,
        c.channel,
        c.credit_rating,
        SUM(s.balance) AS balance,
        SUM(s.balance * l.rate / 12.0) AS interest_income
    FROM fact_risk_snapshot s
    JOIN fact_loan l    ON l.loan_id = s.loan_id
    JOIN dim_customer c ON c.customer_id = l.customer_id
    GROUP BY 1, 2, 3, 4, 5, 6
),
loss AS (
    SELECT
        e.event_month AS month,
        c.region,
        c.industry,
        l.customer_type,
        c.channel,
        c.credit_rating,
        SUM(CASE WHEN e.event_type = '核销' THEN e.amount ELSE 0 END) AS write_off_amount,
        SUM(CASE WHEN e.event_type = '回收' THEN e.amount ELSE 0 END) AS recovery_amount
    FROM fact_loss_event e
    JOIN fact_loan l    ON l.loan_id = e.loan_id
    JOIN dim_customer c ON c.customer_id = l.customer_id
    GROUP BY 1, 2, 3, 4, 5, 6
),
keys AS (
    SELECT month, region, industry, customer_type, channel, credit_rating FROM balance
    UNION
    SELECT month, region, industry, customer_type, channel, credit_rating FROM loss
)
SELECT
    k.month,
    k.region,
    k.industry,
    k.customer_type,
    k.channel,
    k.credit_rating,
    COALESCE(b.balance, 0) AS balance,
    COALESCE(b.interest_income, 0) AS interest_income,
    COALESCE(l.write_off_amount, 0) AS write_off_amount,
    COALESCE(l.recovery_amount, 0) AS recovery_amount
FROM keys k
LEFT JOIN balance b
    ON  b.month = k.month
    AND b.region = k.region
    AND b.industry = k.industry
    AND b.customer_type = k.customer_type
    AND b.channel = k.channel
    AND b.credit_rating = k.credit_rating
LEFT JOIN loss l
    ON  l.month = k.month
    AND l.region = k.region
    AND l.industry = k.industry
    AND l.customer_type = k.customer_type
    AND l.channel = k.channel
    AND l.credit_rating = k.credit_rating;
