#!/usr/bin/env python3
"""
Plot validation results: how CPCV performance in validation carried over to test.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import fetch_validation_set, fetch_test_set
from strategies import STRATEGIES
from validation import validate_strategy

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


def main():
    print("Fetching data...")
    val_data = fetch_validation_set()
    test_data = fetch_test_set()

    n_strats = len(STRATEGIES)

    val_results = {}
    test_results = {}
    print("Running validation...")
    for name, fn in STRATEGIES.items():
        print(f"  {name}...", flush=True)
        val_results[name] = validate_strategy(name, fn, val_data, n_strats)
        test_results[name] = validate_strategy(name, fn, test_data, n_strats)

    names = list(STRATEGIES.keys())

    # Extract data
    val_median = [val_results[n]["cpcv"]["median_sharpe"] for n in names]
    val_std = [val_results[n]["cpcv"]["std_sharpe"] for n in names]
    val_min = [val_results[n]["cpcv"]["min_sharpe"] for n in names]
    val_max = [val_results[n]["cpcv"]["max_sharpe"] for n in names]
    test_median = [test_results[n]["cpcv"]["median_sharpe"] for n in names]
    test_std = [test_results[n]["cpcv"]["std_sharpe"] for n in names]
    test_min = [test_results[n]["cpcv"]["min_sharpe"] for n in names]
    test_max = [test_results[n]["cpcv"]["max_sharpe"] for n in names]
    val_verdicts = [val_results[n]["verdict"] for n in names]
    test_verdicts = [test_results[n]["verdict"] for n in names]
    dsr_vals = [val_results[n]["dsr"]["p_value"] for n in names]
    dsr_tests = [test_results[n]["dsr"]["p_value"] for n in names]

    fig = plt.figure(figsize=(22, 20))
    fig.suptitle("Integrated Validation: How Val Performance Carries Over to Test",
                 fontsize=16, fontweight="bold")

    # ── Plot 1: Val vs Test median CPCV Sharpe scatter ──
    ax1 = fig.add_subplot(2, 2, 1)
    for i, name in enumerate(names):
        color = STRATEGY_COLORS.get(name, "gray")
        bl = "buy & hold" in name.lower()

        # Error bars showing std
        ax1.errorbar(val_median[i], test_median[i],
                     xerr=val_std[i], yerr=test_std[i],
                     fmt="none", ecolor=color, alpha=0.3, capsize=3)

        marker = "*" if bl else "o"
        size = 200 if bl else 120
        ax1.scatter(val_median[i], test_median[i], s=size, c=color,
                    marker=marker, edgecolors="black",
                    linewidth=2.0 if bl else 0.5, zorder=5)
        ax1.annotate(name, (val_median[i], test_median[i]),
                     fontsize=7, ha="left", xytext=(6, 4),
                     textcoords="offset points",
                     fontweight="bold" if bl else "normal")

    # Perfect correlation line
    lims = [-0.5, 1.8]
    ax1.plot(lims, lims, "--", color="gray", alpha=0.5, label="Perfect carry-over")
    ax1.axhline(0.5, color="green", alpha=0.3, linestyle=":", label="CPCV pass threshold (0.5)")
    ax1.axvline(0.5, color="green", alpha=0.3, linestyle=":")

    # Shade quadrants
    ax1.fill_between([0.5, 2], 0.5, 2, alpha=0.05, color="green")  # both pass
    ax1.fill_between([-1, 0.5], -1, 0.5, alpha=0.05, color="red")  # both fail
    ax1.text(1.2, 1.3, "VALIDATED", fontsize=10, color="green", alpha=0.5, fontweight="bold")
    ax1.text(-0.2, -0.1, "OVERFIT", fontsize=10, color="red", alpha=0.5, fontweight="bold")

    ax1.set_xlabel("Validation CPCV Median Sharpe (1971-2000)")
    ax1.set_ylabel("Test CPCV Median Sharpe (2000-present)")
    ax1.set_title("Val vs Test: Does CPCV Sharpe Carry Over?", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)

    # ── Plot 2: CPCV Sharpe distributions (box plot style) ──
    ax2 = fig.add_subplot(2, 2, 2)

    # Sort by test median sharpe
    sorted_idx = sorted(range(len(names)), key=lambda i: test_median[i], reverse=True)
    sorted_names = [names[i] for i in sorted_idx]

    y_pos = np.arange(len(sorted_names))
    bar_height = 0.35

    for j, i in enumerate(sorted_idx):
        color = STRATEGY_COLORS.get(names[i], "gray")
        # Val bar (left of center)
        ax2.barh(j + bar_height/2, val_median[i], bar_height, color=color, alpha=0.4,
                 edgecolor=color, linewidth=1, label="Val" if j == 0 else "")
        ax2.errorbar(val_median[i], j + bar_height/2, xerr=val_std[i],
                     fmt="none", ecolor=color, capsize=3, alpha=0.6)
        # Test bar (right of center)
        ax2.barh(j - bar_height/2, test_median[i], bar_height, color=color, alpha=0.9,
                 edgecolor=color, linewidth=1, label="Test" if j == 0 else "")
        ax2.errorbar(test_median[i], j - bar_height/2, xerr=test_std[i],
                     fmt="none", ecolor="black", capsize=3, alpha=0.6)

    ax2.axvline(0.5, color="green", linestyle=":", alpha=0.5, label="Pass threshold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sorted_names, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("CPCV Median Sharpe (light=Val, dark=Test)")
    ax2.set_title("CPCV Sharpe by Strategy (Val vs Test)", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(True, axis="x", alpha=0.3)

    # ── Plot 3: DSR p-values ──
    ax3 = fig.add_subplot(2, 2, 3)

    for j, i in enumerate(sorted_idx):
        color = STRATEGY_COLORS.get(names[i], "gray")
        ax3.barh(j + bar_height/2, dsr_vals[i], bar_height, color=color, alpha=0.4,
                 edgecolor=color)
        ax3.barh(j - bar_height/2, dsr_tests[i], bar_height, color=color, alpha=0.9,
                 edgecolor=color)

    ax3.axvline(0.95, color="red", linestyle="--", alpha=0.7, label="DSR pass (p>0.95)")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(sorted_names, fontsize=8)
    ax3.invert_yaxis()
    ax3.set_xlabel("Deflated Sharpe Ratio p-value (light=Val, dark=Test)")
    ax3.set_title("DSR: Survives Multiple Testing? (p>0.95 = real)", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.grid(True, axis="x", alpha=0.3)
    ax3.set_xlim(0, 1.05)

    # ── Plot 4: Sharpe degradation (val → test) ──
    ax4 = fig.add_subplot(2, 2, 4)

    degradation = [test_median[i] - val_median[i] for i in range(len(names))]
    sorted_by_deg = sorted(range(len(names)), key=lambda i: degradation[i])

    for j, i in enumerate(sorted_by_deg):
        color = STRATEGY_COLORS.get(names[i], "gray")
        d = degradation[i]
        ax4.barh(j, d, color=color, edgecolor="black", linewidth=0.5, alpha=0.85)
        side = "left" if d >= 0 else "right"
        offset = 0.02 if d >= 0 else -0.02
        ax4.text(d + offset, j, f"{d:+.3f}", va="center", ha=side, fontsize=8)

    ax4.axvline(0, color="black", linewidth=1)
    ax4.set_yticks(range(len(names)))
    ax4.set_yticklabels([names[i] for i in sorted_by_deg], fontsize=8)
    ax4.set_xlabel("Change in CPCV Median Sharpe (Test - Val)")
    ax4.set_title("Sharpe Degradation: Val → Test (right = improved)", fontsize=12, fontweight="bold")
    ax4.grid(True, axis="x", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("plot_validation.png", dpi=150, bbox_inches="tight")
    print("Saved plot_validation.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
