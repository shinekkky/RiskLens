"""分析图表：统一视觉规范，输出 PNG 供 Markdown 报告引用。

配色遵循可访问性约束：分类色固定顺序、不做双 Y 轴、细线条、直接标注。
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from ..config import CHART_DPI, CJK_FONTS
from ..utils import format_metric_value, money

# 参考调色板（已验证色盲可分辨性）
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
GREEN = "#008300"
VIOLET = "#6250d6"
RED = "#e34948"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
CRITICAL = "#d03b3b"
GOOD = "#0ca30c"

_FONT_READY = False


def _setup_font() -> None:
    global _FONT_READY
    if _FONT_READY:
        return
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = "sans-serif"
    _FONT_READY = True


def _style_axes(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def _finish(fig, path: Path, title: str, subtitle: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.text(0.02, 0.97, title, ha="left", va="top", fontsize=13, color=INK, fontweight="bold")
    if subtitle:
        fig.text(0.02, 0.915, subtitle, ha="left", va="top", fontsize=9, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=CHART_DPI, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_trend(
    df: pd.DataFrame,
    path: Path,
    title: str,
    subtitle: str = "",
    value_col: str = "value",
    period_col: str = "period",
    series_col: str | None = None,
    anomalies: Iterable[str] = (),
    unit: str = "%",
) -> Path:
    """趋势折线：支持单序列或多序列，异常时点加标记。"""
    _setup_font()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    _style_axes(ax)

    data = df.copy()
    if series_col and series_col in data.columns:
        for idx, (name, group) in enumerate(data.groupby(series_col, sort=False)):
            group = group.sort_values(period_col)
            ax.plot(
                group[period_col].astype(str),
                group[value_col],
                color=SERIES[idx % len(SERIES)],
                linewidth=2,
                marker="o",
                markersize=4.5,
                label=str(name),
            )
        ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK_SECONDARY)
    else:
        data = data.sort_values(period_col)
        x = data[period_col].astype(str).tolist()
        y = data[value_col].astype(float).to_numpy()
        ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=4.5)
        if y.max() > 0:
            ax.set_ylim(0, max(y) * 1.3)
        ax.set_xticks(range(len(x)))
        ax.set_xticklabels(x, rotation=45, ha="right")

        anomaly_set = set(anomalies)
        for i, period in enumerate(x):
            if period in anomaly_set:
                ax.scatter(i, y[i], s=90, facecolor=CRITICAL, edgecolor=SURFACE, linewidth=2, zorder=5)
                ax.annotate(
                    format_metric_value({"unit": unit}, y[i]),
                    (i, y[i]),
                    textcoords="offset points",
                    xytext=(0, 14),
                    ha="center",
                    fontsize=8,
                    color=CRITICAL,
                )

    if unit == "%":
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.1f}%")
        )
    elif unit == "元":
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: money(v))
        )
    elif unit == "笔":
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
        )
    return _finish(fig, path, title, subtitle)


def plot_contribution(
    decomp: pd.DataFrame,
    path: Path,
    title: str,
    subtitle: str = "",
    group_col: str = "industry",
    value_col: str = "contribution",
    top_n: int = 8,
    unit: str = "pp",
    axis_label: str = "对指标变化的贡献",
) -> Path:
    """贡献度横向条形图：正负值分色，直接标注贡献。"""
    _setup_font()
    data = decomp.copy()
    data = data.reindex(data[value_col].abs().sort_values(ascending=False).index).head(top_n)
    data = data.sort_values(value_col)

    fig, ax = plt.subplots(figsize=(9.5, max(3.4, 0.52 * len(data) + 1.6)))
    _style_axes(ax, grid_axis="x")
    colors = [BLUE if value >= 0 else CRITICAL for value in data[value_col]]
    bars = ax.barh(data[group_col].astype(str), data[value_col] * 100, color=colors, height=0.62)
    ax.axvline(0, color=BASELINE, linewidth=0.8)
    ax.set_xlabel(f"{axis_label}（{unit}）", color=INK_SECONDARY, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}{unit}"))
    for bar, value in zip(bars, data[value_col]):
        if abs(value) < 0.005:
            continue
        offset = 0.02 if value >= 0 else -0.02
        ax.text(
            value * 100 + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{value * 100:+.2f}{unit}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
            color=INK_SECONDARY,
        )
    ax.margins(x=0.18)
    return _finish(fig, path, title, subtitle)


def plot_segment_comparison(
    base: pd.DataFrame,
    current: pd.DataFrame,
    path: Path,
    title: str,
    subtitle: str = "",
    group_col: str = "customer_type",
    value_label: str = "指标值",
    top_n: int = 6,
) -> Path:
    """分组柱状图：基期 vs 当期。"""
    _setup_font()
    b = base.set_index(group_col)["num"] / base.set_index(group_col)["den"]
    c = current.set_index(group_col)["num"] / current.set_index(group_col)["den"]
    frame = pd.DataFrame({"base": b, "current": c}).dropna()
    frame["delta"] = (frame["current"] - frame["base"]).abs()
    frame = frame.sort_values("delta", ascending=False).head(top_n).sort_values("current")

    x = np.arange(len(frame))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    _style_axes(ax)
    bars_b = ax.bar(x - width / 2, frame["base"] * 100, width, color=ORANGE, label="基期")
    bars_c = ax.bar(x + width / 2, frame["current"] * 100, width, color=BLUE, label="当期")
    for bars in (bars_b, bars_c):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK_SECONDARY,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(frame.index.astype(str))
    ax.set_ylabel(value_label, color=INK_SECONDARY, fontsize=9)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK_SECONDARY)
    ax.margins(y=0.18)
    return _finish(fig, path, title, subtitle)


def plot_top_customers(
    customers: pd.DataFrame,
    path: Path,
    title: str,
    subtitle: str = "",
    top_n: int = 12,
) -> Path:
    """高风险客户 TOP N 逾期金额。"""
    _setup_font()
    data = customers.head(top_n).sort_values("overdue_amount")
    fig, ax = plt.subplots(figsize=(9.5, max(3.4, 0.44 * len(data) + 1.6)))
    _style_axes(ax, grid_axis="x")
    ax.barh(data["customer_id"], data["overdue_amount"] / 10_000, color=BLUE, height=0.6)
    for y, value in enumerate(data["overdue_amount"] / 10_000):
        ax.text(value, y, f" {value:.1f}万", va="center", fontsize=8, color=INK_SECONDARY)
    ax.set_xlabel("逾期金额（万元）", color=INK_SECONDARY, fontsize=9)
    ax.margins(x=0.22)
    return _finish(fig, path, title, subtitle)


def plot_shares(
    shares: list[dict],
    path: Path,
    title: str,
    subtitle: str = "",
    dimension_col: str = "dimension",
) -> Path:
    """行业放款份额横向条形图。"""
    _setup_font()
    data = pd.DataFrame(shares).sort_values("share")
    fig, ax = plt.subplots(figsize=(9.5, max(3.2, 0.5 * len(data) + 1.5)))
    _style_axes(ax, grid_axis="x")
    bars = ax.barh(data[dimension_col].astype(str), data["share"] * 100, color=BLUE, height=0.6)
    for bar, value in zip(bars, data["share"] * 100):
        ax.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {value:.1f}%",
            va="center",
            fontsize=9,
            color=INK_SECONDARY,
        )
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("放款金额份额", color=INK_SECONDARY, fontsize=9)
    ax.margins(x=0.18)
    return _finish(fig, path, title, subtitle)
