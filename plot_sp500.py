#!/usr/bin/env python3
"""Plot S&P 500 3x strategy results: val (1962-2000) vs test (2000-present)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from data import fetch_sp500_validation, fetch_sp500_test
from strategies import STRATEGIES, QQQ_STRATEGIES
from scoring import evaluate, _compute_after_tax_equity

COLORS = {
    "Buy & Hold (baseline)":          "black",
    "QQQ Buy & Hold (no leverage)":   "gray",
    "QQQ 200-day SMA":                "#1f77b4",
    "QQQ Golden Cross (50/200)":      "#2ca02c",
    "QQQ Weekly MACD":                "#ff7f0e",
    "TQQQ RSI(14) 30/70":             "#17becf",
    "RSI + Trend Filter":             "#d62728",
    "VIX vs Realized Vol":            "#9467bd",
    "Drawdown Buyer (50%)":           "#bcbd22",
    "Trailing Stop 15%":              "#8c564b",
    "Composite (SMA+MACD+RSI)":       "#e377c2",
    "Yield Curve Inversion":          "#006400",
    "Yield Curve Un-Inversion":       "#ff4500",
    "Yield Curve + SMA200":           "#4169e1",
    "Yield Curve Sizing":             "#daa520",
    "Yield+VIX+SMA Composite":        "#8b008b",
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


def is_baseline(name):
    return "buy & hold" in name.lower() and "qqq" not in name.lower()


def is_qqq(name):
    return "qqq" in name.lower() and "buy & hold" in name.lower()


def main():
    print("Fetching S&P 500 data...")
    val_data = fetch_sp500_validation()
    test_data = fetch_sp500_test()

    fig = plt.figure(figsize=(24, 24))
    fig.suptitle("S&P 500 (3x Simulated): Strategy Comparison\n"
                 "Val: 1962-2000 | Test: 2000-present",
                 fontsize=16, fontweight="bold")

    # Collect all results for sorting
    all_results = {}
    for name, fn in STRATEGIES.items():
        sv = fn(val_data)
        st = fn(test_data)
        vt = evaluate(sv, val_data["TQQQ"], with_taxes=True)["_cagr"] * 100
        tt = evaluate(st, test_data["TQQQ"], with_taxes=True)["_cagr"] * 100
        all_results[name] = {"val_tax": vt, "test_tax": tt}

    # ── Row 1: After-tax equity curves (val left, test right) ──
    ax1a = fig.add_subplot(4, 2, 1)
    ax1b = fig.add_subplot(4, 2, 2)

    for ax, data, title in [
        (ax1a, val_data, "After-Tax Equity: 1962-2000 (val)"),
        (ax1b, test_data, "After-Tax Equity: 2000-present (test)"),
    ]:
        for name, fn in STRATEGIES.items():
            eq = compute_after_tax_eq(fn(data), data["TQQQ"])
            bl = is_baseline(name)
            color = COLORS.get(name, "gray")
            ax.semilogy(eq.index, eq.values, color=color,
                        linewidth=2.5 if bl else 1.2,
                        linestyle="--" if bl else "-",
                        alpha=1.0 if bl else 0.8,
                        zorder=10 if bl else 2,
                        label=name)

        # S&P 500 unleveraged
        qqq_fn = QQQ_STRATEGIES["QQQ Buy & Hold (no leverage)"]
        eq_qqq = compute_equity(qqq_fn(data), data["QQQ"])
        ax.semilogy(eq_qqq.index, eq_qqq.values, color="gray", linewidth=2,
                     linestyle=":", alpha=0.6, label="S&P 500 (no leverage)")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Portfolio Value ($)")
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    ax1a.legend(loc="upper left", fontsize=5.5, ncol=2)

    # ── Row 2: After-tax CAGR bars (val left, test right) ──
    sorted_names = sorted(STRATEGIES.keys(),
                          key=lambda n: all_results[n]["test_tax"], reverse=True)
    y = np.arange(len(sorted_names))

    ax2a = fig.add_subplot(4, 2, 3)
    ax2b = fig.add_subplot(4, 2, 4)

    for ax, key, title in [
        (ax2a, "val_tax", "After-Tax CAGR: 1962-2000"),
        (ax2b, "test_tax", "After-Tax CAGR: 2000-present"),
    ]:
        vals = [all_results[n][key] for n in sorted_names]
        bar_colors = [COLORS.get(n, "gray") for n in sorted_names]

        bars = ax.barh(y, vals, color=bar_colors, edgecolor="white", linewidth=0.5)
        for bar, name in zip(bars, sorted_names):
            if is_baseline(name):
                bar.set_edgecolor("black")
                bar.set_linewidth(2.5)

        ax.set_yticks(y)
        ax.set_yticklabels(sorted_names, fontsize=8)
        for label in ax.get_yticklabels():
            if is_baseline(label.get_text()):
                label.set_fontweight("bold")
        ax.invert_yaxis()
        ax.set_xlabel("CAGR % (after-tax)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        ax.axvline(0, color="black", linewidth=0.5)

        for bar, name in zip(bars, sorted_names):
            v = all_results[name][key]
            ax.text(max(v, 0) + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{v:.1f}%", va="center", fontsize=7.5)

    # ── Row 3: Val vs Test scatter (after-tax CAGR) ──
    ax3 = fig.add_subplot(4, 2, (5, 6))

    val_taxes = [all_results[n]["val_tax"] for n in sorted_names]
    test_taxes = [all_results[n]["test_tax"] for n in sorted_names]

    for i, name in enumerate(sorted_names):
        bl = is_baseline(name)
        color = COLORS.get(name, "gray")
        ax3.scatter(val_taxes[i], test_taxes[i], s=200 if bl else 100,
                    c=color, marker="*" if bl else "o",
                    edgecolors="black", linewidth=2 if bl else 0.5, zorder=5)
        ax3.annotate(name, (val_taxes[i], test_taxes[i]), fontsize=7,
                     ha="left", xytext=(5, 4), textcoords="offset points",
                     fontweight="bold" if bl else "normal")

    # Fit line (exclude extreme outliers)
    vt = np.array(val_taxes)
    tt = np.array(test_taxes)
    mask = ~(np.isnan(vt) | np.isnan(tt) | np.isinf(vt) | np.isinf(tt)) & (vt > -50) & (tt > -50)
    if mask.sum() > 2:
        z = np.polyfit(vt[mask], tt[mask], 1)
        p = np.poly1d(z)
        x_line = np.linspace(vt[mask].min() - 2, vt[mask].max() + 2, 100)
        ax3.plot(x_line, p(x_line), "--", color="red", alpha=0.5, linewidth=2)

    corr = np.corrcoef(vt[mask], tt[mask])[0, 1]
    lims = [min(vt[mask].min(), tt[mask].min()) - 3, max(vt[mask].max(), tt[mask].max()) + 3]
    ax3.plot(lims, lims, ":", color="gray", alpha=0.4)
    ax3.set_xlabel("Validation After-Tax CAGR % (1962-2000)")
    ax3.set_ylabel("Test After-Tax CAGR % (2000-present)")
    ax3.set_title(f"Does Val Predict Test? (after-tax CAGR, r={corr:+.3f})",
                  fontsize=12, fontweight="bold")
    ax3.grid(True, alpha=0.3)

    # ── Row 4: Comparison with Nasdaq results ──
    ax4 = fig.add_subplot(4, 2, (7, 8))
    ax4.axis("off")

    # Table of key strategies
    key_strats = [
        "QQQ 200-day SMA", "QQQ Golden Cross (50/200)", "QQQ Weekly MACD",
        "VIX vs Realized Vol", "Composite (SMA+MACD+RSI)",
        "Yield Curve Inversion", "Yield Curve Un-Inversion",
        "Buy & Hold (baseline)",
    ]

    rows = []
    for name in key_strats:
        r = all_results[name]
        rows.append([name, f"{r['val_tax']:.1f}%", f"{r['test_tax']:.1f}%",
                      "BEAT" if r['test_tax'] > all_results['Buy & Hold (baseline)']['test_tax'] else "",
                      ])

    col_labels = ["Strategy", "Val CAGR\n(after-tax)", "Test CAGR\n(after-tax)", "Beats\nBuy&Hold"]
    table = ax4.table(cellText=rows, colLabels=col_labels, loc="center",
                       cellLoc="center", colLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.0)

    for i, row in enumerate(rows):
        color = COLORS.get(row[0], "white")
        table[i + 1, 0].set_facecolor(color)
        table[i + 1, 0].set_text_props(
            color="white" if color not in ("gray", "#bcbd22", "#daa520", "#e377c2") else "black",
            fontweight="bold")
        if row[3] == "BEAT":
            table[i + 1, 3].set_text_props(color="green", fontweight="bold")

    for j in range(len(col_labels)):
        table[0, j].set_text_props(fontweight="bold")
        table[0, j].set_facecolor("#f0f0f0")

    ax4.set_title("S&P 500 (3x) Key Strategies — After Tax", fontsize=13,
                   fontweight="bold", pad=20)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("plot_sp500.png", dpi=150, bbox_inches="tight")
    print("Saved plot_sp500.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
