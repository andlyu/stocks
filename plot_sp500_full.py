#!/usr/bin/env python3
"""
S&P 500 3x leveraged strategy comparison.
After-tax, both periods side by side.
Val: 1962-2000 | Test: 2000-present
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from data import fetch_sp500_validation, fetch_sp500_test
from strategies import STRATEGIES
from scoring import evaluate, _compute_after_tax_equity


FOCUS = [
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


def compute_equity(signal, prices):
    close = prices["Close"]
    daily_ret = close.pct_change()
    position = signal.shift(1).reindex(daily_ret.index).fillna(0)
    return (1 + daily_ret * position).cumprod()


def compute_after_tax_eq(signal, prices):
    close = prices["Close"]
    position = signal.shift(1).reindex(close.index).fillna(0)
    eq, taxes = _compute_after_tax_equity(position, close)
    return eq / eq.iloc[0]


def drawdown(eq):
    return (eq - eq.cummax()) / eq.cummax()


def cagr_from_eq(eq):
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    if eq.iloc[-1] <= 0:
        return -100.0
    return (eq.iloc[-1] ** (1 / years) - 1) * 100


def is_baseline(name):
    return "buy & hold" in name.lower()


def plot_period(axes_row, data, period_label):
    """Plot equity (pre-tax + after-tax) and drawdowns for one period."""
    ax_pre, ax_tax, ax_dd = axes_row
    tqqq = data["TQQQ"]

    for name in FOCUS:
        fn = STRATEGIES[name]
        sig = fn(data)
        eq_pre = compute_equity(sig, tqqq)
        eq_tax = compute_after_tax_eq(sig, tqqq)
        dd = drawdown(eq_pre)

        bl = is_baseline(name)
        color = COLORS[name]
        lw = 2.5 if bl else 1.5
        ls = "--" if bl else "-"
        alpha = 1.0 if bl else 0.85
        z = 10 if bl else 2

        c_pre = cagr_from_eq(eq_pre)
        c_tax = cagr_from_eq(eq_tax)

        ax_pre.semilogy(eq_pre.index, eq_pre.values, color=color, linewidth=lw,
                        linestyle=ls, alpha=alpha, zorder=z,
                        label=f"{name} ({c_pre:.1f}%)")

        ax_tax.semilogy(eq_tax.index, eq_tax.values, color=color, linewidth=lw,
                        linestyle=ls, alpha=alpha, zorder=z,
                        label=f"{name} ({c_tax:.1f}%)")

        # Only show a subset in drawdowns for readability
        if name in ["Buy & Hold (baseline)", "QQQ 200-day SMA", "Graduated SMA200",
                     "Scale-In SMA200", "Half-Kelly SMA200"]:
            ax_dd.fill_between(dd.index, dd.values, 0, alpha=0.1, color=color)
            ax_dd.plot(dd.index, dd.values, color=color, linewidth=1.2 if not bl else 2,
                       linestyle=ls, label=name)

    ax_pre.set_title(f"{period_label} — PRE-TAX Equity", fontsize=11, fontweight="bold")
    ax_pre.set_ylabel("Portfolio ($)")
    ax_pre.legend(loc="upper left", fontsize=6)
    ax_pre.grid(True, alpha=0.3)
    ax_pre.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    ax_tax.set_title(f"{period_label} — AFTER-TAX Equity", fontsize=11, fontweight="bold")
    ax_tax.set_ylabel("Portfolio ($)")
    ax_tax.legend(loc="upper left", fontsize=6)
    ax_tax.grid(True, alpha=0.3)
    ax_tax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    ax_dd.set_title(f"{period_label} — PRE-TAX Drawdowns", fontsize=11, fontweight="bold")
    ax_dd.set_ylabel("Drawdown")
    ax_dd.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax_dd.legend(loc="lower left", fontsize=7)
    ax_dd.grid(True, alpha=0.3)


def main():
    print("Fetching data...")
    val_data = fetch_sp500_validation()
    test_data = fetch_sp500_test()

    fig = plt.figure(figsize=(26, 22))
    fig.suptitle("S&P 500 3x Leveraged — All Strategies\n"
                 "Validation (1962-2000) vs Test (2000-present)",
                 fontsize=16, fontweight="bold")

    # Layout: 2 rows (val, test) x 3 cols (pre-tax, after-tax, drawdowns)
    ax_val = [fig.add_subplot(2, 3, i) for i in [1, 2, 3]]
    ax_test = [fig.add_subplot(2, 3, i) for i in [4, 5, 6]]

    plot_period(ax_val, val_data, "Validation: 1962-2000")
    plot_period(ax_test, test_data, "Test: 2000-present")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("plot_sp500_full.png", dpi=150, bbox_inches="tight")
    print("Saved plot_sp500_full.png")
    plt.close(fig)

    # ── Also print the numbers ──
    print(f"\n{'Strategy':<28} {'Val Pre':>8} {'Val Tax':>8} {'Test Pre':>9} {'Test Tax':>9} {'Val DD':>8} {'Test DD':>8}")
    print("-" * 85)
    for name in FOCUS:
        fn = STRATEGIES[name]
        sv = fn(val_data)
        st = fn(test_data)
        mv = evaluate(sv, val_data["TQQQ"], with_taxes=False)
        mvt = evaluate(sv, val_data["TQQQ"], with_taxes=True)
        mt = evaluate(st, test_data["TQQQ"], with_taxes=False)
        mtt = evaluate(st, test_data["TQQQ"], with_taxes=True)
        print(f"{name:<28} {mv['CAGR']:>8} {mvt['CAGR']:>8} {mt['CAGR']:>9} {mtt['CAGR']:>9} {mv['Max Drawdown']:>8} {mt['Max Drawdown']:>8}")


if __name__ == "__main__":
    main()
