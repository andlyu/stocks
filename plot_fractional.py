#!/usr/bin/env python3
"""
Plot fractional/scaling strategies vs binary SMA200.
Side-by-side: pre-tax vs after-tax, plus position sizing over time.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from data import fetch_test_set
from strategies import STRATEGIES
from scoring import evaluate, _compute_after_tax_equity


SHOW = [
    "Buy & Hold (baseline)",
    "QQQ 200-day SMA",
    "Graduated SMA200",
    "Half-Kelly SMA200",
    "Scale-In SMA200",
    "Scale-Out Trailing",
    "Graduated SMA + Yield",
    "VIX vs Realized Vol",
    "QQQ Weekly MACD",
]

COLORS = {
    "Buy & Hold (baseline)":     "black",
    "QQQ 200-day SMA":           "#1f77b4",
    "Graduated SMA200":          "#2ca02c",
    "Half-Kelly SMA200":         "#d62728",
    "Scale-In SMA200":           "#ff7f0e",
    "Scale-Out Trailing":        "#8c564b",
    "Graduated SMA + Yield":     "#006400",
    "VIX vs Realized Vol":       "#9467bd",
    "QQQ Weekly MACD":           "#e377c2",
}

LINESTYLES = {
    "Buy & Hold (baseline)":     "--",
    "QQQ 200-day SMA":           "-",
    "Graduated SMA200":          "-",
    "Half-Kelly SMA200":         "-",
    "Scale-In SMA200":           "-",
    "Scale-Out Trailing":        "-",
    "Graduated SMA + Yield":     "-",
    "VIX vs Realized Vol":       ":",
    "QQQ Weekly MACD":           ":",
}


def compute_equity(signal, prices):
    close = prices["Close"]
    daily_ret = close.pct_change()
    position = signal.shift(1).reindex(daily_ret.index).fillna(0)
    return (1 + daily_ret * position).cumprod()


def compute_after_tax_eq(signal, prices):
    close = prices["Close"]
    position = signal.shift(1).reindex(close.index).fillna(0)
    eq, _ = _compute_after_tax_equity(position, close)
    return eq / eq.iloc[0]


def drawdown(eq):
    return (eq - eq.cummax()) / eq.cummax()


def cagr(eq):
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return (eq.iloc[-1] ** (1 / years) - 1) * 100


def main():
    print("Fetching data...")
    data = fetch_test_set()
    tqqq = data["TQQQ"]

    # Compute all signals and metrics
    signals = {}
    eq_pre = {}
    eq_tax = {}
    metrics_pre = {}
    metrics_tax = {}

    for name in SHOW:
        fn = STRATEGIES[name]
        sig = fn(data)
        signals[name] = sig
        eq_pre[name] = compute_equity(sig, tqqq)
        eq_tax[name] = compute_after_tax_eq(sig, tqqq)
        metrics_pre[name] = evaluate(sig, tqqq, with_taxes=False)
        metrics_tax[name] = evaluate(sig, tqqq, with_taxes=True)

    fig = plt.figure(figsize=(24, 28))
    fig.suptitle("Fractional Position Sizing vs Binary SMA200\n"
                 "TQQQ (3x Nasdaq), 1999-present",
                 fontsize=16, fontweight="bold")

    # ── Row 1: Pre-tax (left) vs After-tax (right) equity ──
    ax1a = fig.add_subplot(5, 2, 1)
    ax1b = fig.add_subplot(5, 2, 2)

    for ax, eq_dict, title in [
        (ax1a, eq_pre, "PRE-TAX Equity ($1 start)"),
        (ax1b, eq_tax, "AFTER-TAX Equity (37% short / 20% long)"),
    ]:
        for name in SHOW:
            eq = eq_dict[name]
            bl = "buy & hold" in name.lower()
            color = COLORS[name]
            ls = LINESTYLES[name]
            lw = 2.5 if bl else 1.8
            c = cagr(eq)
            ax.semilogy(eq.index, eq.values, color=color, linewidth=lw,
                        linestyle=ls, alpha=1.0 if bl else 0.85,
                        zorder=10 if bl else 2,
                        label=f"{name} ({c:.1f}%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Portfolio Value ($)")
        ax.legend(loc="upper left", fontsize=6.5)
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # ── Row 2: Drawdowns pre-tax (left) vs after-tax (right) ──
    ax2a = fig.add_subplot(5, 2, 3)
    ax2b = fig.add_subplot(5, 2, 4)

    # Only show fractional + SMA200 + baseline for clarity
    dd_show = ["Buy & Hold (baseline)", "QQQ 200-day SMA", "Graduated SMA200",
               "Scale-In SMA200", "Half-Kelly SMA200"]

    for ax, eq_dict, title in [
        (ax2a, eq_pre, "PRE-TAX Drawdowns"),
        (ax2b, eq_tax, "AFTER-TAX Drawdowns"),
    ]:
        for name in dd_show:
            dd = drawdown(eq_dict[name])
            bl = "buy & hold" in name.lower()
            color = COLORS[name]
            ax.fill_between(dd.index, dd.values, 0, alpha=0.1, color=color)
            ax.plot(dd.index, dd.values, color=color,
                    linewidth=2.0 if bl else 1.2,
                    linestyle="--" if bl else "-",
                    label=name)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Drawdown")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.legend(loc="lower left", fontsize=8)
        ax.grid(True, alpha=0.3)

    # ── Row 3: Position sizing over time (what fraction are you holding?) ──
    ax3 = fig.add_subplot(5, 2, (5, 6))

    pos_show = ["QQQ 200-day SMA", "Graduated SMA200", "Scale-In SMA200",
                "Half-Kelly SMA200", "Scale-Out Trailing"]

    for i, name in enumerate(pos_show):
        sig = signals[name]
        position = sig.shift(1).reindex(tqqq.index).fillna(0)
        color = COLORS[name]
        # Offset each strategy slightly for visibility
        ax3.fill_between(position.index, i + position.values * 0.85, i,
                         color=color, alpha=0.5, step="post")
        ax3.text(position.index[0] - pd.Timedelta(days=300), i + 0.4,
                 name, fontsize=8, va="center", ha="right", fontweight="bold",
                 color=color)

    ax3.set_ylim(-0.3, len(pos_show) + 0.3)
    ax3.set_yticks([])
    ax3.set_title("Position Size Over Time (height = fraction invested, 1.0 = all-in)",
                  fontsize=12, fontweight="bold")
    ax3.grid(True, axis="x", alpha=0.3)

    # ── Row 4: CAGR bar chart (pre-tax left, after-tax right) ──
    ax4a = fig.add_subplot(5, 2, 7)
    ax4b = fig.add_subplot(5, 2, 8)

    sorted_names = sorted(SHOW, key=lambda n: metrics_tax[n]["_cagr"], reverse=True)
    y = np.arange(len(sorted_names))

    for ax, metrics, title in [
        (ax4a, metrics_pre, "PRE-TAX CAGR"),
        (ax4b, metrics_tax, "AFTER-TAX CAGR"),
    ]:
        vals = [metrics[n]["_cagr"] * 100 for n in sorted_names]
        bar_colors = [COLORS[n] for n in sorted_names]
        bars = ax.barh(y, vals, color=bar_colors, edgecolor="white", linewidth=0.5)

        for bar, name in zip(bars, sorted_names):
            if "buy & hold" in name.lower():
                bar.set_edgecolor("black")
                bar.set_linewidth(2)

        ax.set_yticks(y)
        ax.set_yticklabels(sorted_names, fontsize=8)
        for label in ax.get_yticklabels():
            if "buy & hold" in label.get_text().lower():
                label.set_fontweight("bold")
        ax.invert_yaxis()
        ax.set_xlabel("CAGR %")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        ax.axvline(0, color="black", linewidth=0.5)

        for bar, name in zip(bars, sorted_names):
            v = metrics[name]["_cagr"] * 100
            ax.text(max(v, 0) + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{v:.1f}%", va="center", fontsize=8)

    # ── Row 5: Summary table ──
    ax5 = fig.add_subplot(5, 2, (9, 10))
    ax5.axis("off")

    rows = []
    for name in sorted_names:
        mp = metrics_pre[name]
        mt = metrics_tax[name]
        rows.append([
            name, mp["CAGR"], mt["CAGR"], mp["Max Drawdown"],
            mp["Sharpe"], mp["Trades"], mp["Exposure"],
        ])

    col_labels = ["Strategy", "CAGR\n(pre-tax)", "CAGR\n(after-tax)", "Max DD",
                   "Sharpe", "Trades", "Exposure"]
    table = ax5.table(cellText=rows, colLabels=col_labels, loc="center",
                       cellLoc="center", colLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)

    for i, row in enumerate(rows):
        color = COLORS.get(row[0], "white")
        table[i + 1, 0].set_facecolor(color)
        light_text = color not in ("#bcbd22", "#e377c2", "#ff7f0e", "#2ca02c")
        table[i + 1, 0].set_text_props(
            color="white" if light_text else "black", fontweight="bold")

    for j in range(len(col_labels)):
        table[0, j].set_text_props(fontweight="bold")
        table[0, j].set_facecolor("#f0f0f0")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("plot_fractional.png", dpi=150, bbox_inches="tight")
    print("Saved plot_fractional.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
