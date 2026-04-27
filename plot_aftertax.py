#!/usr/bin/env python3
"""Plot after-tax CAGR for val and test periods side by side."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import fetch_validation_set, fetch_test_set
from strategies import STRATEGIES
from scoring import evaluate

SHOW = [
    "QQQ Weekly MACD",
    "VIX vs Realized Vol",
    "QQQ Golden Cross (50/200)",
    "Yield Curve Inversion",
    "Yield Curve Un-Inversion",
    "Trailing Stop 15%",
    "QQQ 200-day SMA",
    "Composite (SMA+MACD+RSI)",
    "Buy & Hold (baseline)",
]

COLORS = {
    "Buy & Hold (baseline)":          "black",
    "QQQ 200-day SMA":                "#1f77b4",
    "QQQ Golden Cross (50/200)":      "#2ca02c",
    "QQQ Weekly MACD":                "#ff7f0e",
    "VIX vs Realized Vol":            "#9467bd",
    "Trailing Stop 15%":              "#8c564b",
    "Composite (SMA+MACD+RSI)":       "#e377c2",
    "Yield Curve Inversion":          "#006400",
    "Yield Curve Un-Inversion":       "#ff4500",
}


def main():
    print("Fetching data...")
    val_data = fetch_validation_set()
    test_data = fetch_test_set()

    data = {}
    for name in SHOW:
        fn = STRATEGIES[name]
        sv = fn(val_data)
        st = fn(test_data)
        data[name] = {
            "val_pre": evaluate(sv, val_data["TQQQ"], with_taxes=False)["_cagr"] * 100,
            "val_tax": evaluate(sv, val_data["TQQQ"], with_taxes=True)["_cagr"] * 100,
            "test_pre": evaluate(st, test_data["TQQQ"], with_taxes=False)["_cagr"] * 100,
            "test_tax": evaluate(st, test_data["TQQQ"], with_taxes=True)["_cagr"] * 100,
        }

    # Sort by test after-tax CAGR
    sorted_names = sorted(SHOW, key=lambda n: data[n]["test_tax"], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    fig.suptitle("After-Tax CAGR: Validation (1971-2000) vs Test (2000-present)\n"
                 "Tax: 37% short-term / 20% long-term",
                 fontsize=15, fontweight="bold")

    y = np.arange(len(sorted_names))
    bar_h = 0.35

    # ── Left: Validation period ──
    ax = axes[0]
    for i, name in enumerate(sorted_names):
        color = COLORS.get(name, "gray")
        d = data[name]
        # Pre-tax (light)
        ax.barh(i + bar_h / 2, d["val_pre"], bar_h, color=color, alpha=0.3,
                edgecolor=color, linewidth=1)
        # After-tax (solid)
        ax.barh(i - bar_h / 2, d["val_tax"], bar_h, color=color, alpha=0.9,
                edgecolor=color, linewidth=1)
        # Tax drag annotation
        drag = d["val_tax"] - d["val_pre"]
        ax.text(max(d["val_pre"], d["val_tax"]) + 0.5, i,
                f"tax drag: {drag:+.1f}%", va="center", fontsize=8, alpha=0.7)

    ax.set_yticks(y)
    ax.set_yticklabels(sorted_names, fontsize=10)
    for label in ax.get_yticklabels():
        name = label.get_text()
        if "buy & hold" in name.lower():
            label.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel("CAGR %")
    ax.set_title("Validation: 1971-2000\n(light = pre-tax, dark = after-tax)", fontsize=12)
    ax.grid(True, axis="x", alpha=0.3)
    ax.axvline(0, color="black", linewidth=0.5)

    # ── Right: Test period ──
    ax = axes[1]
    for i, name in enumerate(sorted_names):
        color = COLORS.get(name, "gray")
        d = data[name]
        ax.barh(i + bar_h / 2, d["test_pre"], bar_h, color=color, alpha=0.3,
                edgecolor=color, linewidth=1)
        ax.barh(i - bar_h / 2, d["test_tax"], bar_h, color=color, alpha=0.9,
                edgecolor=color, linewidth=1)
        drag = d["test_tax"] - d["test_pre"]
        ax.text(max(d["test_pre"], d["test_tax"]) + 0.3, i,
                f"tax drag: {drag:+.1f}%", va="center", fontsize=8, alpha=0.7)

    ax.set_yticks(y)
    ax.set_yticklabels(sorted_names, fontsize=10)
    for label in ax.get_yticklabels():
        name = label.get_text()
        if "buy & hold" in name.lower():
            label.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel("CAGR %")
    ax.set_title("Test: 2000-present\n(light = pre-tax, dark = after-tax)", fontsize=12)
    ax.grid(True, axis="x", alpha=0.3)
    ax.axvline(0, color="black", linewidth=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    # ── Add correlation annotation ──
    val_tax = np.array([data[n]["val_tax"] for n in sorted_names])
    test_tax = np.array([data[n]["test_tax"] for n in sorted_names])
    val_pre = np.array([data[n]["val_pre"] for n in sorted_names])
    test_pre = np.array([data[n]["test_pre"] for n in sorted_names])
    corr_tax = np.corrcoef(val_tax, test_tax)[0, 1]
    corr_pre = np.corrcoef(val_pre, test_pre)[0, 1]

    fig.text(0.5, 0.01,
             f"Cross-period correlation:  Pre-tax CAGR r={corr_pre:+.3f}  |  "
             f"After-tax CAGR r={corr_tax:+.3f}  |  "
             f"Tax acts as natural overfitting penalty",
             ha="center", fontsize=11, style="italic",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))

    fig.savefig("plot_aftertax.png", dpi=150, bbox_inches="tight")
    print("Saved plot_aftertax.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
