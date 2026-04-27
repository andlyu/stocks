#!/usr/bin/env python3
"""
Plot strategy comparison: Validation vs Test, Pre-tax vs After-tax.
4 panels total.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from data import fetch_validation_set, fetch_test_set
from strategies import STRATEGIES, QQQ_STRATEGIES
from scoring import evaluate, composite_score, _compute_after_tax_equity


def compute_equity(signal: pd.Series, prices: pd.DataFrame) -> pd.Series:
    close = prices["Close"]
    daily_ret = close.pct_change()
    position = signal.shift(1).reindex(daily_ret.index).fillna(0)
    strat_ret = daily_ret * position
    return (1 + strat_ret).cumprod()


def compute_after_tax_equity(signal: pd.Series, prices: pd.DataFrame) -> pd.Series:
    close = prices["Close"]
    position = signal.shift(1).reindex(close.index).fillna(0)
    eq, _ = _compute_after_tax_equity(position, close)
    return eq / eq.iloc[0]  # normalize to start at 1


def is_baseline(name: str) -> bool:
    return "buy & hold" in name.lower() and "qqq" not in name.lower()


def is_qqq_baseline(name: str) -> bool:
    return "qqq" in name.lower() and "buy & hold" in name.lower()


STRATEGY_COLORS = {
    "Buy & Hold (baseline)":          "black",
    "QQQ Buy & Hold (no leverage)":   "black",
    "QQQ 200-day SMA":                "#1f77b4",
    "QQQ Golden Cross (50/200)":      "#2ca02c",
    "QQQ Weekly MACD":                "#ff7f0e",
    "TQQQ RSI(14) 30/70":             "#17becf",
    "RSI + Trend Filter":             "#d62728",
    "VIX vs Realized Vol":            "#9467bd",
    "Drawdown Buyer (50%)":           "#bcbd22",
    "Trailing Stop 15%":              "#8c564b",
    "Composite (SMA+MACD+RSI)":       "#e377c2",
    "Yield Curve Inversion":          "#006400",  # dark green
    "Yield Curve Un-Inversion":       "#ff4500",  # orange-red
    "Yield Curve + SMA200":           "#4169e1",  # royal blue
    "Yield Curve Sizing":             "#daa520",  # goldenrod
    "Yield+VIX+SMA Composite":        "#8b008b",  # dark magenta
}


def plot_period(ax, data, title, with_taxes=False):
    """Plot equity curves for one period on a given axis."""
    tqqq = data["TQQQ"]
    qqq = data["QQQ"]
    results = {}

    eq_fn = compute_after_tax_equity if with_taxes else compute_equity
    eval_kwargs = {"with_taxes": with_taxes} if with_taxes else {}

    # TQQQ strategies
    for name, fn in STRATEGIES.items():
        signal = fn(data)
        eq = eq_fn(signal, tqqq)
        m = evaluate(signal, tqqq, **eval_kwargs)
        score = composite_score(m)
        results[name] = (eq, score, m["CAGR"], m["Max Drawdown"])

    # QQQ (unleveraged)
    for name, fn in QQQ_STRATEGIES.items():
        signal = fn(data)
        eq = eq_fn(signal, qqq)
        m = evaluate(signal, qqq, **eval_kwargs)
        score = composite_score(m)
        results[name] = (eq, score, m["CAGR"], m["Max Drawdown"])

    ranked = sorted(results.items(), key=lambda x: x[1][1], reverse=True)

    for name, (eq, score, cagr, maxdd) in ranked:
        bl = is_baseline(name)
        qqq_bl = is_qqq_baseline(name)
        color = STRATEGY_COLORS.get(name, "gray")
        label = f"{name}  Score:{score}  CAGR:{cagr}  MaxDD:{maxdd}"
        ax.semilogy(eq.index, eq.values, label=label,
                    color=color,
                    linewidth=3.0 if (bl or qqq_bl) else 1.5,
                    alpha=1.0 if (bl or qqq_bl) else 0.85,
                    linestyle=":" if qqq_bl else ("--" if bl else "-"),
                    zorder=10 if (bl or qqq_bl) else 2)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend(loc="upper left", fontsize=6, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))


def main():
    print("Fetching data...")
    val_data = fetch_validation_set()
    test_data = fetch_test_set()

    fig, axes = plt.subplots(2, 2, figsize=(24, 16))
    fig.suptitle("TQQQ Strategies: Pre-Tax vs After-Tax (37% short-term / 20% long-term)",
                 fontsize=16, fontweight="bold")

    # Top row: pre-tax
    plot_period(axes[0, 0], val_data,
                "PRE-TAX — Validation: Nasdaq 1971–2000", with_taxes=False)
    plot_period(axes[0, 1], test_data,
                "PRE-TAX — Test: QQQ 2000–present", with_taxes=False)

    # Bottom row: after-tax
    plot_period(axes[1, 0], val_data,
                "AFTER-TAX — Validation: Nasdaq 1971–2000", with_taxes=True)
    plot_period(axes[1, 1], test_data,
                "AFTER-TAX — Test: QQQ 2000–present", with_taxes=True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("plot_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved plot_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
