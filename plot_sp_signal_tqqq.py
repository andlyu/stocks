#!/usr/bin/env python3
"""
Plot: S&P 500 SMA200 signal → buy TQQQ
Shows the signal, equity curve, and comparison with alternatives.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import yfinance as yf


def fetch_clean(ticker):
    df = yf.download(ticker, period="max", auto_adjust=True, progress=False)
    df = df.droplevel("Ticker", axis=1) if isinstance(df.columns, pd.MultiIndex) else df
    return df


def main():
    print("Fetching data...")
    sp500 = fetch_clean("^GSPC")
    qqq = fetch_clean("QQQ")

    # Simulate TQQQ from QQQ
    qqq_ret = qqq["Close"].pct_change()
    tqqq_price = pd.Series(index=qqq.index, dtype=float)
    tqqq_price.iloc[0] = 100.0
    for i in range(1, len(tqqq_price)):
        tqqq_price.iloc[i] = tqqq_price.iloc[i - 1] * (1 + qqq_ret.iloc[i] * 3 - 0.0095 / 252)

    start = "1999-03-10"
    common = sp500.index.intersection(qqq.index)
    common = common[common >= start]

    sp_close = sp500["Close"].reindex(common)
    qqq_close = qqq["Close"].reindex(common)
    tqqq_close = tqqq_price.reindex(common)

    # S&P 500 200-day SMA signal
    sp_ma200 = sp_close.rolling(200).mean()
    signal = (sp_close > sp_ma200).astype(int)

    # Equity curves
    def equity(sig, price):
        ret = price.pct_change()
        pos = sig.shift(1).fillna(0)
        return (1 + ret * pos).cumprod()

    eq_sp_tqqq = equity(signal, tqqq_close)       # S&P signal → TQQQ
    eq_hold_tqqq = equity(pd.Series(1, index=common), tqqq_close)  # TQQQ buy & hold
    eq_hold_qqq = equity(pd.Series(1, index=common), qqq_close)    # QQQ buy & hold
    eq_hold_sp = equity(pd.Series(1, index=common), sp_close)      # S&P buy & hold

    # After-tax equity using scoring module
    from scoring import _compute_after_tax_equity
    tqqq_df = pd.DataFrame({"Close": tqqq_close})
    qqq_df = pd.DataFrame({"Close": qqq_close})

    position = signal.shift(1).fillna(0)
    eq_sp_tqqq_tax, _ = _compute_after_tax_equity(position, tqqq_close)
    eq_sp_tqqq_tax = eq_sp_tqqq_tax / eq_sp_tqqq_tax.iloc[0]

    hold_pos = pd.Series(1, index=common)
    eq_hold_tqqq_tax, _ = _compute_after_tax_equity(hold_pos, tqqq_close)
    eq_hold_tqqq_tax = eq_hold_tqqq_tax / eq_hold_tqqq_tax.iloc[0]

    # Drawdowns
    def drawdown(eq):
        return (eq - eq.cummax()) / eq.cummax()

    def cagr_from_eq(eq):
        years = (eq.index[-1] - eq.index[0]).days / 365.25
        return (eq.iloc[-1] ** (1 / years) - 1) * 100

    fig = plt.figure(figsize=(20, 26))
    fig.suptitle("Strategy: S&P 500 SMA200 Signal → Buy TQQQ\n"
                 "Timing from S&P 500, returns from 3x Nasdaq",
                 fontsize=16, fontweight="bold")

    # ── Panel 1: S&P 500 with SMA200 and signal regions ──
    ax1 = fig.add_subplot(6, 2, (1, 2))
    ax1.plot(sp_close.index, sp_close.values, color="black", linewidth=1, label="S&P 500")
    ax1.plot(sp_ma200.index, sp_ma200.values, color="blue", linewidth=1, alpha=0.7, label="200-day SMA")

    # Shade green when signal=1, red when signal=0
    for i in range(1, len(signal)):
        if signal.iloc[i] == 1:
            ax1.axvspan(signal.index[i - 1], signal.index[i], alpha=0.08, color="green")
        else:
            ax1.axvspan(signal.index[i - 1], signal.index[i], alpha=0.08, color="red")

    ax1.set_title("S&P 500 with 200-day SMA (green = BUY TQQQ, red = CASH)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("S&P 500 Price")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Pre-tax equity (left) and After-tax equity (right) ──
    ax2a = fig.add_subplot(6, 2, 3)
    ax2b = fig.add_subplot(6, 2, 4)

    # Pre-tax
    ax2a.semilogy(eq_sp_tqqq.index, eq_sp_tqqq.values, color="#ff7f0e", linewidth=2.5,
                  label=f"S&P SMA200 → TQQQ ({cagr_from_eq(eq_sp_tqqq):.1f}%)")
    ax2a.semilogy(eq_hold_tqqq.index, eq_hold_tqqq.values, color="black", linewidth=2, linestyle="--",
                  label=f"TQQQ Buy & Hold ({cagr_from_eq(eq_hold_tqqq):.1f}%)")
    ax2a.semilogy(eq_hold_qqq.index, eq_hold_qqq.values, color="gray", linewidth=1.5, linestyle=":",
                  label=f"QQQ Buy & Hold ({cagr_from_eq(eq_hold_qqq):.1f}%)")
    ax2a.semilogy(eq_hold_sp.index, eq_hold_sp.values, color="lightgray", linewidth=1.5, linestyle=":",
                  label=f"S&P Buy & Hold ({cagr_from_eq(eq_hold_sp):.1f}%)")
    ax2a.set_title("PRE-TAX Equity ($1 start)", fontsize=11, fontweight="bold")
    ax2a.set_ylabel("Portfolio Value ($)")
    ax2a.legend(loc="upper left", fontsize=8)
    ax2a.grid(True, alpha=0.3)
    ax2a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # After-tax
    ax2b.semilogy(eq_sp_tqqq_tax.index, eq_sp_tqqq_tax.values, color="#ff7f0e", linewidth=2.5,
                  label=f"S&P SMA200 → TQQQ ({cagr_from_eq(eq_sp_tqqq_tax):.1f}%)")
    ax2b.semilogy(eq_hold_tqqq_tax.index, eq_hold_tqqq_tax.values, color="black", linewidth=2, linestyle="--",
                  label=f"TQQQ Buy & Hold ({cagr_from_eq(eq_hold_tqqq_tax):.1f}%)")
    ax2b.semilogy(eq_hold_qqq.index, eq_hold_qqq.values, color="gray", linewidth=1.5, linestyle=":",
                  label=f"QQQ Buy & Hold ({cagr_from_eq(eq_hold_qqq):.1f}%)")
    ax2b.semilogy(eq_hold_sp.index, eq_hold_sp.values, color="lightgray", linewidth=1.5, linestyle=":",
                  label=f"S&P Buy & Hold ({cagr_from_eq(eq_hold_sp):.1f}%)")
    ax2b.set_title("AFTER-TAX Equity (37% short / 20% long)", fontsize=11, fontweight="bold")
    ax2b.set_ylabel("Portfolio Value ($)")
    ax2b.legend(loc="upper left", fontsize=8)
    ax2b.grid(True, alpha=0.3)
    ax2b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # ── Panel 3: Drawdowns ──
    ax3 = fig.add_subplot(6, 2, (5, 6))
    dd_strat = drawdown(eq_sp_tqqq)
    dd_hold = drawdown(eq_hold_tqqq)

    ax3.fill_between(dd_hold.index, dd_hold.values, 0, alpha=0.15, color="black")
    ax3.plot(dd_hold.index, dd_hold.values, color="black", linewidth=1.5, linestyle="--",
             label="TQQQ Buy & Hold")
    ax3.fill_between(dd_strat.index, dd_strat.values, 0, alpha=0.2, color="#ff7f0e")
    ax3.plot(dd_strat.index, dd_strat.values, color="#ff7f0e", linewidth=1.5,
             label="S&P SMA200 → TQQQ")

    ax3.set_title("Drawdowns", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Drawdown")
    ax3.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax3.legend(loc="lower left", fontsize=9)
    ax3.grid(True, alpha=0.3)

    # ── Panel 4: Signal timeline ──
    ax4 = fig.add_subplot(6, 2, (7, 8))
    position = signal.shift(1).fillna(0)
    ax4.fill_between(position.index, position.values, 0, step="post",
                     color="#ff7f0e", alpha=0.6)
    ax4.set_ylim(-0.1, 1.3)
    ax4.set_yticks([0, 1])
    ax4.set_yticklabels(["CASH", "IN TQQQ"], fontsize=10)
    ax4.set_title("Position: In TQQQ or Cash", fontsize=12, fontweight="bold")
    ax4.grid(True, axis="x", alpha=0.3)

    # Annotate major exits
    exits = position.diff()
    sell_dates = exits[exits == -1].index
    for d in sell_dates[:20]:
        ax4.annotate("", xy=(d, 0.1), xytext=(d, 0.9),
                     arrowprops=dict(arrowstyle="->", color="red", alpha=0.3))

    # ── Panel 5: Rolling 1-year return comparison ──
    ax5 = fig.add_subplot(6, 2, (9, 10))
    ret_strat = tqqq_close.pct_change()
    pos = signal.shift(1).fillna(0)
    strat_daily = ret_strat * pos
    rolling_strat = (1 + strat_daily).rolling(252).apply(lambda x: x.prod() - 1, raw=True) * 100
    rolling_hold = (1 + ret_strat).rolling(252).apply(lambda x: x.prod() - 1, raw=True) * 100

    ax5.plot(rolling_strat.index, rolling_strat.values, color="#ff7f0e", linewidth=1,
             label="S&P SMA200 → TQQQ", alpha=0.85)
    ax5.plot(rolling_hold.index, rolling_hold.values, color="black", linewidth=1,
             linestyle="--", label="TQQQ Buy & Hold", alpha=0.5)
    ax5.axhline(0, color="black", linewidth=0.5)
    ax5.set_title("Rolling 1-Year Return (%)", fontsize=12, fontweight="bold")
    ax5.set_ylabel("Return %")
    ax5.legend(loc="upper left", fontsize=9)
    ax5.grid(True, alpha=0.3)

    # ── Panel 6: Summary table ──
    ax6 = fig.add_subplot(6, 2, (11, 12))
    ax6.axis("off")

    rows = [
        ["S&P SMA200 → TQQQ", f"{cagr_from_eq(eq_sp_tqqq):.1f}%",
         f"{cagr_from_eq(eq_sp_tqqq_tax):.1f}%",
         f"{drawdown(eq_sp_tqqq).min():.1%}", "193"],
        ["TQQQ Buy & Hold", f"{cagr_from_eq(eq_hold_tqqq):.1f}%",
         f"{cagr_from_eq(eq_hold_tqqq_tax):.1f}%",
         f"{drawdown(eq_hold_tqqq).min():.1%}", "1"],
        ["QQQ Buy & Hold", f"{cagr_from_eq(eq_hold_qqq):.1f}%",
         f"{cagr_from_eq(eq_hold_qqq):.1f}%",
         f"{drawdown(eq_hold_qqq).min():.1%}", "1"],
        ["S&P 500 Buy & Hold", f"{cagr_from_eq(eq_hold_sp):.1f}%",
         f"{cagr_from_eq(eq_hold_sp):.1f}%",
         f"{drawdown(eq_hold_sp).min():.1%}", "1"],
    ]
    col_labels = ["Strategy", "CAGR\n(pre-tax)", "CAGR\n(after-tax)", "Max\nDrawdown", "Trades"]
    table = ax6.table(cellText=rows, colLabels=col_labels, loc="center",
                       cellLoc="center", colLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.2)
    for j in range(len(col_labels)):
        table[0, j].set_text_props(fontweight="bold")
        table[0, j].set_facecolor("#f0f0f0")
    table[1, 0].set_facecolor("#ff7f0e")
    table[1, 0].set_text_props(color="white", fontweight="bold")
    table[2, 0].set_facecolor("black")
    table[2, 0].set_text_props(color="white", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("plot_sp_signal_tqqq.png", dpi=150, bbox_inches="tight")
    print("Saved plot_sp_signal_tqqq.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
