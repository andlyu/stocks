#!/usr/bin/env python3
"""Plot val vs test correlations: pre-tax and after-tax."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import fetch_validation_set, fetch_test_set
from strategies import STRATEGIES
from scoring import evaluate

STRATEGY_COLORS = {
    "Buy & Hold (baseline)":          "black",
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


def is_baseline(name):
    return "buy & hold" in name.lower()


def main():
    print("Fetching data...")
    val_data = fetch_validation_set()
    test_data = fetch_test_set()

    names = []
    val_pre = []
    val_tax = []
    test_pre = []
    test_tax = []

    for name, fn in STRATEGIES.items():
        signal_v = fn(val_data)
        signal_t = fn(test_data)

        mv_pre = evaluate(signal_v, val_data["TQQQ"], with_taxes=False)
        mv_tax = evaluate(signal_v, val_data["TQQQ"], with_taxes=True)
        mt_pre = evaluate(signal_t, test_data["TQQQ"], with_taxes=False)
        mt_tax = evaluate(signal_t, test_data["TQQQ"], with_taxes=True)

        names.append(name)
        val_pre.append(mv_pre["_cagr"] * 100)
        val_tax.append(mv_tax["_cagr"] * 100)
        test_pre.append(mt_pre["_cagr"] * 100)
        test_tax.append(mt_tax["_cagr"] * 100)

    val_pre = np.array(val_pre)
    val_tax = np.array(val_tax)
    test_pre = np.array(test_pre)
    test_tax = np.array(test_tax)

    corr_pre = np.corrcoef(val_pre, test_pre)[0, 1]
    corr_tax = np.corrcoef(val_tax, test_tax)[0, 1]
    corr_cross = np.corrcoef(val_pre, test_tax)[0, 1]

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    fig.suptitle("Does Validation Performance Predict Test Performance?",
                 fontsize=16, fontweight="bold")

    def plot_scatter(ax, x, y, xlabel, ylabel, title, corr_val):
        for i, name in enumerate(names):
            bl = is_baseline(name)
            color = STRATEGY_COLORS.get(name, "gray")
            marker = "*" if bl else "o"
            size = 250 if bl else 120
            ax.scatter(x[i], y[i], s=size, c=color, marker=marker,
                       edgecolors="black", linewidth=2.0 if bl else 0.5, zorder=5)
            ax.annotate(name, (x[i], y[i]), fontsize=6.5, ha="left",
                        xytext=(5, 4), textcoords="offset points",
                        fontweight="bold" if bl else "normal")

        # Fit line
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() > 2:
            z = np.polyfit(x[mask], y[mask], 1)
            p = np.poly1d(z)
            x_line = np.linspace(x[mask].min() - 5, x[mask].max() + 5, 100)
            ax.plot(x_line, p(x_line), "--", color="red", alpha=0.5, linewidth=2)

        # Perfect carry-over line
        lims = [min(x.min(), y.min()) - 5, max(x.max(), y.max()) + 5]
        ax.plot(lims, lims, ":", color="gray", alpha=0.4, label="Perfect carry-over")

        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"{title}\nr = {corr_val:+.3f}", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plot_scatter(axes[0], val_pre, test_pre,
                 "Validation CAGR % (pre-tax)", "Test CAGR % (pre-tax)",
                 "Pre-Tax vs Pre-Tax", corr_pre)

    plot_scatter(axes[1], val_tax, test_tax,
                 "Validation CAGR % (after-tax)", "Test CAGR % (after-tax)",
                 "After-Tax vs After-Tax", corr_tax)

    plot_scatter(axes[2], val_pre, test_tax,
                 "Validation CAGR % (pre-tax)", "Test CAGR % (after-tax)",
                 "Pre-Tax Val → After-Tax Test", corr_cross)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("plot_correlation.png", dpi=150, bbox_inches="tight")
    print("Saved plot_correlation.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
