"""全局配置与路径。"""
from __future__ import annotations

import os
from pathlib import Path

# src/risklens/config.py -> parents[0]=risklens, [1]=src, [2]=项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
SQL_DIR = PROJECT_ROOT / "sql"
CONFIG_DIR = PROJECT_ROOT / "config"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = Path(os.environ.get("RISKLENS_DB_PATH", DATA_DIR / "risklens.db"))
TRACE_DB_PATH = Path(
    os.environ.get("RISKLENS_TRACE_DB_PATH", DATA_DIR / "agent_trace.db")
)

REPORTS_DIR = PROJECT_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
EVALUATION_RESULTS_PATH = REPORTS_DIR / "latest_evaluation.json"

SCHEMA_SQL = SQL_DIR / "schema.sql"

# 数据窗口：最近 24 个自然月（截至 2026-10）
DATA_END_MONTH = "2026-10"
DATA_MONTHS = 24

# 分析窗口（月）
DEFAULT_TREND_MONTHS = 12
DEFAULT_ANALYSIS_MONTHS = 3
MAX_PLAN_MONTHS = 36

# SQL 安全
MAX_RESULT_ROWS = 100_000
DEFAULT_TOP_N = 20

# Agent 执行约束
MAX_STEPS = 24
MAX_RETRIES_PER_TOOL = 2
MAX_TASK_SECONDS = 90.0
# 单阶段预算：均取配置值与请求剩余时间的最小值
PLANNER_TIMEOUT_SECONDS = float(os.environ.get("RISKLENS_PLANNER_TIMEOUT", "30"))
SQL_TIMEOUT_SECONDS = float(os.environ.get("RISKLENS_SQL_TIMEOUT", "30"))
# 安全模型制品：只接受版本化 JSON，超过上限直接拒绝
MODEL_ARTIFACT_MAX_BYTES = 8 * 1024 * 1024

# LLM Planner（可选）。未配置 API Key 时自动使用规则 Planner。
LLM_MODEL = os.environ.get("RISKLENS_LLM_MODEL", "claude-opus-5-5")
LLM_ENABLED = os.environ.get("RISKLENS_LLM_ENABLED", "auto")  # auto / on / off
LLM_TIMEOUT_SECONDS = float(os.environ.get("RISKLENS_LLM_TIMEOUT", "45"))

# 图表
CHART_DPI = 150
CJK_FONTS = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "DejaVu Sans",
]


def ensure_dirs() -> None:
    """创建运行所需目录。"""
    for path in (DATA_DIR, RAW_DIR, REPORTS_DIR, CHARTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
