#!/usr/bin/env python3
"""
Plot equity curves and key metrics for all TQQQ strategies.
Saves 4 separate PNGs for easy viewing.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from data import fetch_all
from strategies import STRATEGIES
from scoring import evaluate, composite_score


def compute_equity(signal: pd.Series, tqqq: pd.DataFrame) -> pd.Series:
    """Return the equity curve (starting at $1) for a strategy signal."""
    close = tqqq["Close"]
    daily_ret = close.pct_change()
    position = signal.shift(1).reindex(daily_ret.index).fillna(0)
    strat_ret = daily_ret * position
    equity = (1 + strat_ret).cumprod()
    return equity


def compute_drawdown(equity: pd.Series) -> pd.Series:
    """Return drawdown series from equity curve."""
    running_max = equity.cummax()
    return (equity - running_max) / running_max


def is_baseline(name: str) -> bool:
    return "baseline" in name.lower() or "buy & hold" in name.lower()


def main():
    print("Fetching data...")
    data = fetch_all()
    tqqq = data["TQQQ"]

    # Run all strategies
    equities = {}
    drawdowns = {}
    scores = {}
    metrics_all = {}

    for name, strategy_fn in STRATEGIES.items():
        signal = strategy_fn(data)
        eq = compute_equity(signal, tqqq)
        equities[name] = eq
        drawdowns[name] = compute_drawdown(eq)
        m = evaluate(signal, tqqq)
        scores[name] = composite_score(m)
        metrics_all[name] = m

    # Sort by score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ranked_names = [name for name, _ in ranked]

    # Color palette
    colors = plt.cm.tab10(np.linspace(0, 1, len(ranked_names)))
    color_map = {name: colors[i] for i, name in enumerate(ranked_names)}

    # ── Figure 1: Equity curves (log scale) ──
    fig1, ax1 = plt.subplots(figsize=(16, 8))
    for name in ranked_names:
        eq = equities[name]
        label = f"{name} (Score: {scores[name]})"
        bl = is_baseline(name)
        ax1.semilogy(eq.index, eq.values, label=label, color=color_map[name],
                     linewidth=3.0 if bl else 1.2, alpha=1.0 if bl else 0.85,
                     zorder=10 if bl else 2)

    ax1.set_title("TQQQ Strategy Equity Curves (log scale, $1 start)", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend(loc="upper left", fontsize=8, ncol=2)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    fig1.tight_layout()
    fig1.savefig("plot1_equity.png", dpi=150, bbox_inches="tight")
    print("Saved plot1_equity.png")
    plt.close(fig1)

    # ── Figure 2: Drawdowns ──
    fig2, ax2 = plt.subplots(figsize=(16, 6))
    dd_names = list(ranked_names[:5])
    baseline_name = "Buy & Hold (baseline)"
    if baseline_name not in dd_names:
        dd_names.append(baseline_name)
    for name in dd_names:
        dd = drawdowns[name]
        bl = is_baseline(name)
        ax2.fill_between(dd.index, dd.values, 0, alpha=0.25 if bl else 0.15, color=color_map[name])
        ax2.plot(dd.index, dd.values, label=name, color=color_map[name],
                 linewidth=2.5 if bl else 0.8, zorder=10 if bl else 2)

    ax2.set_title("Drawdowns (top 5 + baseline)", fontsize=14, fontweight="bold")
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("plot2_drawdowns.png", dpi=150, bbox_inches="tight")
    print("Saved plot2_drawdowns.png")
    plt.close(fig2)

    # ── Figure 3: Score bar chart ──
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    y_pos = range(len(ranked_names))
    bars = ax3.barh(
        y_pos,
        [scores[n] for n in ranked_names],
        color=[color_map[n] for n in ranked_names],
        edgecolor="white",
        linewidth=0.5,
    )
    for bar, name in zip(bars, ranked_names):
        if is_baseline(name):
            bar.set_edgecolor("black")
            bar.set_linewidth(2.5)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(ranked_names, fontsize=10)
    for label in ax3.get_yticklabels():
        if is_baseline(label.get_text()):
            label.set_fontweight("bold")
    ax3.set_xlabel("Composite Score (0-100)")
    ax3.set_title("Strategy Rankings", fontsize=14, fontweight="bold")
    ax3.invert_yaxis()
    ax3.grid(True, axis="x", alpha=0.3)
    for bar, name in zip(bars, ranked_names):
        ax3.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{scores[name]}", va="center", fontsize=10, fontweight="bold")
    fig3.tight_layout()
    fig3.savefig("plot3_rankings.png", dpi=150, bbox_inches="tight")
    print("Saved plot3_rankings.png")
    plt.close(fig3)

    # ── Figure 4: Risk vs Return scatter ──
    fig4, ax4 = plt.subplots(figsize=(12, 8))
    for name in ranked_names:
        m = metrics_all[name]
        cagr = m["_cagr"] * 100
        max_dd = m["_max_dd"] * 100
        bl = is_baseline(name)
        size = scores[name] * 8 if not bl else max(scores[name] * 8, 200)
        ax4.scatter(max_dd, cagr, s=size, color=color_map[name],
                    edgecolors="black", linewidth=2.5 if bl else 0.5,
                    zorder=10 if bl else 5, alpha=1.0 if bl else 0.85,
                    marker="*" if bl else "o")
        ax4.annotate(name, (max_dd, cagr), fontsize=9 if bl else 7,
                     fontweight="bold" if bl else "normal",
                     ha="left", xytext=(5, 3), textcoords="offset points")

    ax4.set_xlabel("Max Drawdown (%)")
    ax4.set_ylabel("CAGR (%)")
    ax4.set_title("Risk vs Return (bubble size = composite score)", fontsize=14, fontweight="bold")
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color="black", linewidth=0.5)
    fig4.tight_layout()
    fig4.savefig("plot4_risk_return.png", dpi=150, bbox_inches="tight")
    print("Saved plot4_risk_return.png")
    plt.close(fig4)

    print("\nAll 4 plots saved!")


if __name__ == "__main__":
    main()
