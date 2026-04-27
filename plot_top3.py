#!/usr/bin/env python3
"""
Deep dive on the 3 validated strategies: Weekly MACD, VIX vs Realized Vol, Golden Cross.
Shows equity curves, drawdowns, signal timeline, and key metrics side by side.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from data import fetch_validation_set, fetch_test_set
from strategies import (STRATEGIES, vix_filter, qqq_weekly_macd, qqq_golden_cross,
                        buy_and_hold, yield_curve_inversion, yield_curve_uninversion,
                        QQQ_STRATEGIES)
from scoring import evaluate, _compute_after_tax_equity

TOP3 = {
    "QQQ Weekly MACD":                ("#ff7f0e", qqq_weekly_macd),
    "VIX vs Realized Vol":            ("#9467bd", vix_filter),
    "QQQ Golden Cross (50/200)":      ("#2ca02c", qqq_golden_cross),
    "Yield Curve Inversion":          ("#006400", yield_curve_inversion),
    "Yield Curve Un-Inversion":       ("#ff4500", yield_curve_uninversion),
}

BASELINES = {
    "TQQQ Buy & Hold":               ("black", buy_and_hold, "--"),
}


def compute_equity(signal, prices):
    close = prices["Close"]
    daily_ret = close.pct_change()
    position = signal.shift(1).reindex(daily_ret.index).fillna(0)
    return (1 + daily_ret * position).cumprod()


def compute_drawdown(equity):
    return (equity - equity.cummax()) / equity.cummax()


def compute_after_tax_eq(signal, prices):
    close = prices["Close"]
    position = signal.shift(1).reindex(close.index).fillna(0)
    eq, _ = _compute_after_tax_equity(position, close)
    return eq / eq.iloc[0]


def main():
    print("Fetching data...")
    val_data = fetch_validation_set()
    test_data = fetch_test_set()

    # Also get QQQ baseline
    qqq_buy_hold_fn = QQQ_STRATEGIES["QQQ Buy & Hold (no leverage)"]

    fig = plt.figure(figsize=(24, 28))
    fig.suptitle("Top 3 Validated Strategies — Deep Dive",
                 fontsize=18, fontweight="bold", y=0.995)

    # ── Row 1: Equity curves (val + test combined, pre-tax) ──
    ax1 = fig.add_subplot(5, 2, (1, 2))

    for name, (color, fn) in TOP3.items():
        for label_suffix, data, ls in [("", val_data, "-"), ("", test_data, "-")]:
            eq = compute_equity(fn(data), data["TQQQ"])
            if data is val_data:
                ax1.semilogy(eq.index, eq.values, color=color, linewidth=2, alpha=0.85,
                             label=f"{name}" if data is val_data else None)
            else:
                # Scale test to start where val ended (for visual continuity)
                ax1.semilogy(eq.index, eq.values, color=color, linewidth=2, alpha=0.85)

    # Baselines
    for name, (color, fn, ls) in BASELINES.items():
        for data in [val_data, test_data]:
            eq = compute_equity(fn(data), data["TQQQ"])
            ax1.semilogy(eq.index, eq.values, color=color, linewidth=2.5,
                         linestyle=ls, alpha=0.7,
                         label=name if data is val_data else None)

    # QQQ baseline
    for data in [val_data, test_data]:
        eq = compute_equity(qqq_buy_hold_fn(data), data["QQQ"])
        ax1.semilogy(eq.index, eq.values, color="gray", linewidth=2,
                     linestyle=":", alpha=0.6,
                     label="QQQ (no leverage)" if data is val_data else None)

    ax1.axvline(pd.Timestamp("2000-03-10"), color="red", linestyle="--", alpha=0.3)
    ax1.text(pd.Timestamp("1998-01-01"), 0.5, "← VALIDATION", fontsize=9, alpha=0.5)
    ax1.text(pd.Timestamp("2001-01-01"), 0.5, "TEST →", fontsize=9, alpha=0.5)
    ax1.set_title("Pre-Tax Equity Curves ($1 start per period)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # ── Row 2: After-tax equity — val (left) and test (right) ──
    ax2a = fig.add_subplot(5, 2, 3)
    ax2b = fig.add_subplot(5, 2, 4)

    for ax2, period_data, title in [
        (ax2a, val_data, "After-Tax Equity: 1971-2000 (validation)"),
        (ax2b, test_data, "After-Tax Equity: 2000-present (test)"),
    ]:
        for name, (color, fn) in TOP3.items():
            eq = compute_after_tax_eq(fn(period_data), period_data["TQQQ"])
            ax2.semilogy(eq.index, eq.values, color=color, linewidth=2, label=name)

        for name, (color, fn, ls) in BASELINES.items():
            eq = compute_after_tax_eq(fn(period_data), period_data["TQQQ"])
            ax2.semilogy(eq.index, eq.values, color=color, linewidth=2.5,
                         linestyle=ls, alpha=0.7, label=name)

        eq_qqq = compute_equity(qqq_buy_hold_fn(period_data), period_data["QQQ"])
        ax2.semilogy(eq_qqq.index, eq_qqq.values, color="gray", linewidth=2,
                     linestyle=":", alpha=0.6, label="QQQ (no leverage)")

        ax2.set_title(title, fontsize=11, fontweight="bold")
        ax2.set_ylabel("Portfolio Value ($)")
        ax2.legend(loc="upper left", fontsize=7)
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # ── Row 3: Drawdowns (test period) ──
    ax3 = fig.add_subplot(5, 2, (5, 6))

    for name, (color, fn) in TOP3.items():
        eq = compute_equity(fn(test_data), test_data["TQQQ"])
        dd = compute_drawdown(eq)
        ax3.fill_between(dd.index, dd.values, 0, alpha=0.15, color=color)
        ax3.plot(dd.index, dd.values, color=color, linewidth=1.2, label=name)

    for name, (color, fn, ls) in BASELINES.items():
        eq = compute_equity(fn(test_data), test_data["TQQQ"])
        dd = compute_drawdown(eq)
        ax3.fill_between(dd.index, dd.values, 0, alpha=0.1, color=color)
        ax3.plot(dd.index, dd.values, color=color, linewidth=2, linestyle=ls,
                 alpha=0.7, label=name)

    ax3.set_title("Drawdowns (2000-present)", fontsize=13, fontweight="bold")
    ax3.set_ylabel("Drawdown")
    ax3.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax3.legend(loc="lower left", fontsize=9)
    ax3.grid(True, alpha=0.3)

    # ── Row 4: Signal timeline (when in vs out) ──
    ax4 = fig.add_subplot(5, 2, (7, 8))

    strat_list = list(TOP3.items())
    for i, (name, (color, fn)) in enumerate(strat_list):
        signal = fn(test_data)
        position = signal.shift(1).reindex(test_data["TQQQ"].index).fillna(0)
        # Plot as filled regions
        ax4.fill_between(position.index, i + position.values * 0.8, i,
                         color=color, alpha=0.6, step="post")
        ax4.text(position.index[0] - pd.Timedelta(days=200), i + 0.4,
                 name, fontsize=9, va="center", ha="right", fontweight="bold")

    ax4.set_ylim(-0.2, len(strat_list) + 0.2)
    ax4.set_yticks([])
    ax4.set_title("Signal Timeline: In Market (filled) vs Out (empty) — 2000-present",
                  fontsize=13, fontweight="bold")
    ax4.grid(True, axis="x", alpha=0.3)

    # ── Row 5: Metrics comparison table ──
    ax5 = fig.add_subplot(5, 2, (9, 10))
    ax5.axis("off")

    # Compute all metrics
    rows = []
    all_names = list(TOP3.keys()) + list(BASELINES.keys()) + ["QQQ (no leverage)"]

    for name, (color, fn) in TOP3.items():
        signal = fn(test_data)
        m_pre = evaluate(signal, test_data["TQQQ"], with_taxes=False)
        m_tax = evaluate(signal, test_data["TQQQ"], with_taxes=True)
        rows.append([name, m_pre["CAGR"], m_tax["CAGR"], m_pre["Max Drawdown"],
                      m_pre["Sharpe"], m_pre["Trades"], m_pre["Avg Hold (days)"],
                      m_pre["Exposure"]])

    for name, (color, fn, ls) in BASELINES.items():
        signal = fn(test_data)
        m_pre = evaluate(signal, test_data["TQQQ"], with_taxes=False)
        m_tax = evaluate(signal, test_data["TQQQ"], with_taxes=True)
        rows.append([name, m_pre["CAGR"], m_tax["CAGR"], m_pre["Max Drawdown"],
                      m_pre["Sharpe"], m_pre["Trades"], m_pre["Avg Hold (days)"],
                      m_pre["Exposure"]])

    signal_qqq = qqq_buy_hold_fn(test_data)
    m_qqq = evaluate(signal_qqq, test_data["QQQ"], with_taxes=False)
    rows.append(["QQQ (no leverage)", m_qqq["CAGR"], m_qqq["CAGR"], m_qqq["Max Drawdown"],
                  m_qqq["Sharpe"], m_qqq["Trades"], m_qqq["Avg Hold (days)"],
                  m_qqq["Exposure"]])

    col_labels = ["Strategy", "CAGR\n(pre-tax)", "CAGR\n(after-tax)", "Max\nDrawdown",
                   "Sharpe", "Trades", "Avg Hold\n(days)", "Exposure"]

    table = ax5.table(cellText=rows, colLabels=col_labels, loc="center",
                       cellLoc="center", colLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)

    # Color the strategy name cells
    color_map = {**{n: c for n, (c, _) in TOP3.items()},
                 **{n: c for n, (c, _, __) in BASELINES.items()},
                 "QQQ (no leverage)": "gray"}

    for i, row in enumerate(rows):
        name = row[0]
        color = color_map.get(name, "white")
        table[i + 1, 0].set_facecolor(color)
        table[i + 1, 0].set_text_props(color="white" if color not in ("gray", "#bcbd22", "#daa520") else "black",
                                         fontweight="bold")

    # Bold header
    for j in range(len(col_labels)):
        table[0, j].set_text_props(fontweight="bold")
        table[0, j].set_facecolor("#f0f0f0")

    ax5.set_title("Key Metrics Comparison (2000-present)", fontsize=13,
                   fontweight="bold", pad=20)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig("plot_top3.png", dpi=150, bbox_inches="tight")
    print("Saved plot_top3.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
