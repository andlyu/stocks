#!/usr/bin/env python3
"""
Fractional position sizing CPCV analysis on S&P 500.
Val: 1962-2000 (CPCV) | Test: 2000-present (charts)
ALL metrics are after-tax (37% short / 20% long).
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
from validation import validate_strategy, print_validation_report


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


def compute_after_tax_eq(signal, prices):
    close = prices["Close"]
    position = signal.shift(1).reindex(close.index).fillna(0)
    eq, taxes = _compute_after_tax_equity(position, close)
    return eq / eq.iloc[0], taxes


def drawdown(eq):
    return (eq - eq.cummax()) / eq.cummax()


def cagr_from_eq(eq):
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return (eq.iloc[-1] ** (1 / years) - 1) * 100


def main():
    print("=" * 95)
    print("  FRACTIONAL POSITION SIZING — CPCV + AFTER-TAX ANALYSIS")
    print("  S&P 500 (3x simulated)")
    print("  Val: 1962-2000 (CPCV) | Test: 2000-present (charts)")
    print("  All metrics: AFTER-TAX (37% short-term / 20% long-term)")
    print("=" * 95)

    print("\nFetching data...")
    val_data = fetch_sp500_validation()
    test_data = fetch_sp500_test()

    print(f"  Val:  {val_data['TQQQ'].index[0].date()} to {val_data['TQQQ'].index[-1].date()}")
    print(f"  Test: {test_data['TQQQ'].index[0].date()} to {test_data['TQQQ'].index[-1].date()}")

    # ── CPCV validation (1962-2000) ──
    print(f"\n{'=' * 95}")
    print("  CPCV VALIDATION (after-tax metrics)")
    print(f"{'=' * 95}")

    n_strats = len(FOCUS)
    val_results = []
    for name in FOCUS:
        fn = STRATEGIES[name]
        print(f"  {name}...", flush=True)
        r = validate_strategy(name, fn, val_data, n_strats)
        val_results.append(r)
    print_validation_report(val_results)

    # ── After-tax metrics on both periods ──
    print(f"\n{'=' * 95}")
    print("  AFTER-TAX METRICS COMPARISON")
    print(f"{'=' * 95}")
    print(f"\n  {'Strategy':<28} {'Val CAGR':>9} {'Test CAGR':>10} {'Val MaxDD':>10} {'Test MaxDD':>11} {'Trades(V)':>10} {'Trades(T)':>10}")
    print(f"  {'-'*28} {'-'*9} {'-'*10} {'-'*10} {'-'*11} {'-'*10} {'-'*10}")

    test_metrics = {}
    val_metrics = {}
    for name in FOCUS:
        fn = STRATEGIES[name]
        mv = evaluate(fn(val_data), val_data["TQQQ"], with_taxes=True)
        mt = evaluate(fn(test_data), test_data["TQQQ"], with_taxes=True)
        val_metrics[name] = mv
        test_metrics[name] = mt
        print(f"  {name:<28} {mv['CAGR']:>9} {mt['CAGR']:>10} {mv['Max Drawdown']:>10} {mt['Max Drawdown']:>11} {mv['Trades']:>10} {mt['Trades']:>10}")

    # ── Drawdown reduction vs binary SMA200 ──
    binary_v = val_metrics["QQQ 200-day SMA"]["_max_dd"]
    binary_t = test_metrics["QQQ 200-day SMA"]["_max_dd"]

    print(f"\n  Drawdown reduction vs binary SMA200 (after-tax):")
    print(f"  Binary SMA200: Val {binary_v:.1%} | Test {binary_t:.1%}")
    print(f"\n  {'Strategy':<28} {'Val MaxDD':>10} {'DD Saved':>9} {'Test MaxDD':>11} {'DD Saved':>9}")
    print(f"  {'-'*28} {'-'*10} {'-'*9} {'-'*11} {'-'*9}")

    for name in FOCUS:
        if name == "QQQ 200-day SMA":
            continue
        v_dd = val_metrics[name]["_max_dd"]
        t_dd = test_metrics[name]["_max_dd"]
        v_saved = (v_dd - binary_v) * 100
        t_saved = (t_dd - binary_t) * 100
        print(f"  {name:<28} {v_dd:>9.1%} {v_saved:>+8.1f}pp {t_dd:>10.1%} {t_saved:>+8.1f}pp")

    # ══════════════════════════════════════════════════════════════════
    # CHARTS on test period (2000-present), all after-tax
    # ══════════════════════════════════════════════════════════════════
    print("\nGenerating charts...")
    tqqq = test_data["TQQQ"]

    # Compute after-tax equity curves
    eq_curves = {}
    for name in FOCUS:
        fn = STRATEGIES[name]
        sig = fn(test_data)
        eq, _ = compute_after_tax_eq(sig, tqqq)
        eq_curves[name] = eq

    fig = plt.figure(figsize=(22, 24))
    fig.suptitle("Fractional Position Sizing — After-Tax Performance\n"
                 "S&P 500 3x Simulated, 2000-present (37% short / 20% long)",
                 fontsize=16, fontweight="bold")

    # ── Panel 1: After-tax equity curves ──
    ax1 = fig.add_subplot(4, 1, 1)
    for name in FOCUS:
        eq = eq_curves[name]
        bl = "buy & hold" in name.lower()
        c = cagr_from_eq(eq)
        ax1.semilogy(eq.index, eq.values, color=COLORS[name],
                     linewidth=2.5 if bl else 1.8,
                     linestyle="--" if bl else "-",
                     alpha=1.0 if bl else 0.85,
                     zorder=10 if bl else 2,
                     label=f"{name} ({c:.1f}%)")
    ax1.set_title("After-Tax Equity Curves ($1 start, log scale)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend(loc="upper left", fontsize=7.5)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # ── Panel 2: After-tax drawdowns ──
    ax2 = fig.add_subplot(4, 1, 2)
    dd_show = ["Buy & Hold (baseline)", "QQQ 200-day SMA", "Graduated SMA200",
               "Scale-In SMA200", "Half-Kelly SMA200"]
    for name in dd_show:
        dd = drawdown(eq_curves[name])
        bl = "buy & hold" in name.lower()
        ax2.fill_between(dd.index, dd.values, 0, alpha=0.1, color=COLORS[name])
        ax2.plot(dd.index, dd.values, color=COLORS[name],
                 linewidth=2.0 if bl else 1.2,
                 linestyle="--" if bl else "-",
                 label=name)
    ax2.set_title("After-Tax Drawdowns", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: Position sizing over time ──
    ax3 = fig.add_subplot(4, 1, 3)
    pos_show = ["QQQ 200-day SMA", "Graduated SMA200", "Scale-In SMA200",
                "Half-Kelly SMA200", "Scale-Out Trailing"]
    for i, name in enumerate(pos_show):
        sig = STRATEGIES[name](test_data)
        position = sig.shift(1).reindex(tqqq.index).fillna(0)
        ax3.fill_between(position.index, i + position.values * 0.85, i,
                         color=COLORS[name], alpha=0.5, step="post")
        ax3.text(position.index[0] - pd.Timedelta(days=300), i + 0.4,
                 name, fontsize=8, va="center", ha="right", fontweight="bold",
                 color=COLORS[name])
    ax3.set_ylim(-0.3, len(pos_show) + 0.3)
    ax3.set_yticks([])
    ax3.set_title("Position Size Over Time (height = fraction invested)",
                  fontsize=13, fontweight="bold")
    ax3.grid(True, axis="x", alpha=0.3)

    # ── Panel 4: Summary table ──
    ax4 = fig.add_subplot(4, 1, 4)
    ax4.axis("off")

    sorted_names = sorted(FOCUS, key=lambda n: test_metrics[n]["_cagr"], reverse=True)
    rows = []
    for name in sorted_names:
        mt = test_metrics[name]
        rows.append([name, mt["CAGR"], mt["Max Drawdown"], mt["Sharpe"],
                      mt["Trades"], mt["Exposure"],
                      mt.get("Taxes Paid", "$0")])

    col_labels = ["Strategy", "CAGR\n(after-tax)", "Max DD\n(after-tax)",
                   "Sharpe", "Trades", "Exposure", "Taxes\nPaid"]
    table = ax4.table(cellText=rows, colLabels=col_labels, loc="center",
                       cellLoc="center", colLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.0)

    for i, row in enumerate(rows):
        color = COLORS.get(row[0], "white")
        table[i + 1, 0].set_facecolor(color)
        light = color not in ("#bcbd22", "#e377c2", "#ff7f0e", "#2ca02c")
        table[i + 1, 0].set_text_props(
            color="white" if light else "black", fontweight="bold")
    for j in range(len(col_labels)):
        table[0, j].set_text_props(fontweight="bold")
        table[0, j].set_facecolor("#f0f0f0")

    ax4.set_title("After-Tax Metrics (2000-present)", fontsize=13,
                   fontweight="bold", pad=20)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("plot_fractional_cpcv.png", dpi=150, bbox_inches="tight")
    print("Saved plot_fractional_cpcv.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
