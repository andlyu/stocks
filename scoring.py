"""
Scoring engine: evaluate and rank buy/sell timing strategies.

Given a signal series (1=in, 0=out) and TQQQ price data, compute standardized
performance metrics and a composite score.
"""

import pandas as pd
import numpy as np


def _compute_after_tax_equity(
    position: pd.Series,
    close: pd.Series,
    short_term_rate: float = 0.37,
    long_term_rate: float = 0.20,
) -> tuple[pd.Series, float]:
    """Simulate equity curve with yearly tax payments on realized gains.

    Tracks each trade's entry price and hold duration. At year-end, taxes
    are paid on all gains realized that year at the appropriate rate
    (short-term < 365 days, long-term >= 365 days). Losses carry forward.

    Returns (after_tax_equity, total_taxes_paid).
    """
    dates = close.index
    shares = 0.0
    cash = 1.0  # start with $1
    entry_price = 0.0
    entry_date = None
    current_year = dates[0].year
    ytd_short_gains = 0.0
    ytd_long_gains = 0.0
    loss_carryforward = 0.0
    total_taxes = 0.0

    equity_values = []

    for i in range(len(dates)):
        date = dates[i]
        price = close.iloc[i]

        # Year-end tax settlement
        if date.year != current_year:
            # Net gains against loss carryforward
            net_short = ytd_short_gains
            net_long = ytd_long_gains

            total_gains = net_short + net_long
            if total_gains > 0:
                # Apply loss carryforward
                offset = min(loss_carryforward, total_gains)
                # Offset long-term first (lower tax rate), then short-term
                long_offset = min(offset, net_long)
                short_offset = offset - long_offset
                net_long -= long_offset
                net_short -= short_offset
                loss_carryforward -= offset

                tax = max(0, net_short) * short_term_rate + max(0, net_long) * long_term_rate
                cash -= tax
                total_taxes += tax
            else:
                loss_carryforward += abs(total_gains)

            ytd_short_gains = 0.0
            ytd_long_gains = 0.0
            current_year = date.year

        prev_pos = position.iloc[i - 1] if i > 0 else 0
        curr_pos = position.iloc[i]

        # Target value in shares vs current
        target_value = (cash + shares * price) * curr_pos
        current_value = shares * price

        if curr_pos > prev_pos and cash > 0:
            # Buying more — increase position
            buy_amount = min(cash, target_value - current_value)
            if buy_amount > 0:
                new_shares = buy_amount / price
                if shares == 0:
                    entry_price = price
                    entry_date = date
                else:
                    # Weighted average entry price
                    total_cost = shares * entry_price + new_shares * price
                    entry_price = total_cost / (shares + new_shares)
                shares += new_shares
                cash -= buy_amount

        elif curr_pos < prev_pos and shares > 0:
            # Selling some or all — decrease position
            if curr_pos == 0:
                sell_shares = shares  # sell all
            else:
                sell_shares = shares - (target_value / price)
                sell_shares = max(0, min(sell_shares, shares))

            if sell_shares > 0:
                proceeds = sell_shares * price
                gain = sell_shares * (price - entry_price)
                hold_days = (date - entry_date).days if entry_date else 0

                if gain >= 0:
                    if hold_days >= 365:
                        ytd_long_gains += gain
                    else:
                        ytd_short_gains += gain
                else:
                    if hold_days >= 365:
                        ytd_long_gains += gain
                    else:
                        ytd_short_gains += gain

                shares -= sell_shares
                cash += proceeds

        # Portfolio value
        portfolio_value = cash + shares * price
        equity_values.append(portfolio_value)

    return pd.Series(equity_values, index=dates), total_taxes


def evaluate(signal: pd.Series, tqqq: pd.DataFrame, with_taxes: bool = False,
             short_term_rate: float = 0.37, long_term_rate: float = 0.20) -> dict:
    """Evaluate a strategy signal against TQQQ daily returns.

    Args:
        signal: Series of 1 (in TQQQ) or 0 (in cash), indexed by date.
                Signal on day D determines position for day D+1.
        tqqq: TQQQ OHLCV DataFrame.
        with_taxes: If True, simulate yearly tax payments on realized gains.
        short_term_rate: Tax rate for holdings < 1 year (default 37%).
        long_term_rate: Tax rate for holdings >= 1 year (default 20%).

    Returns:
        Dict of performance metrics.
    """
    close = tqqq["Close"]
    daily_ret = close.pct_change()

    # Shift signal by 1: today's signal -> tomorrow's return
    position = signal.shift(1).reindex(daily_ret.index).fillna(0)

    # Strategy returns (when out, earn 0 — i.e. cash)
    strat_ret = daily_ret * position
    strat_ret = strat_ret.dropna()

    # Cumulative equity curve (pre-tax)
    equity = (1 + strat_ret).cumprod()

    # After-tax equity if requested
    total_taxes = 0.0
    if with_taxes:
        tax_equity, total_taxes = _compute_after_tax_equity(
            position, close, short_term_rate, long_term_rate
        )
        # Use after-tax equity for all metrics
        equity = tax_equity / tax_equity.iloc[0]  # normalize to start at 1

    # --- Core metrics ---
    total_return = equity.iloc[-1] - 1 if len(equity) > 0 else 0
    years = len(strat_ret) / 252
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

    # Max drawdown
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_drawdown = drawdown.min()

    # Sharpe ratio (annualized, risk-free = 0 for simplicity)
    sharpe = (strat_ret.mean() / strat_ret.std()) * np.sqrt(252) if strat_ret.std() > 0 else 0

    # Sortino ratio (downside deviation only)
    downside = strat_ret[strat_ret < 0].std()
    sortino = (strat_ret.mean() / downside) * np.sqrt(252) if downside > 0 else 0

    # Win rate (of days in the market)
    in_market = strat_ret[position == 1]
    win_rate = (in_market > 0).mean() if len(in_market) > 0 else 0

    # Exposure (% of days in the market)
    exposure = position.mean()

    # Return per unit exposure (efficiency)
    efficiency = cagr / exposure if exposure > 0 else 0

    # Recovery factor: total return / |max drawdown|
    recovery_factor = total_return / abs(max_drawdown) if max_drawdown != 0 else 0

    # Calmar ratio: CAGR / |max drawdown|
    calmar = cagr / abs(max_drawdown) if max_drawdown != 0 else 0

    # Number of trades (signal transitions)
    trades = (position.diff().abs() > 0).sum()

    # Average trade duration (days)
    in_streaks = (position == 1).astype(int)
    streak_starts = (in_streaks.diff() == 1)
    num_entries = streak_starts.sum()
    avg_trade_days = in_market.count() / num_entries if num_entries > 0 else 0

    result = {
        "Total Return": f"{total_return:.1%}",
        "CAGR": f"{cagr:.1%}",
        "Max Drawdown": f"{max_drawdown:.1%}",
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
        "Calmar": round(calmar, 2),
        "Win Rate (daily)": f"{win_rate:.1%}",
        "Exposure": f"{exposure:.1%}",
        "Efficiency (CAGR/Exp)": f"{efficiency:.1%}",
        "Recovery Factor": round(recovery_factor, 1),
        "Trades": int(trades),
        "Avg Hold (days)": round(avg_trade_days, 1),
        # Raw values for composite scoring
        "_cagr": cagr,
        "_max_dd": max_drawdown,
        "_sharpe": sharpe,
        "_sortino": sortino,
        "_calmar": calmar,
        "_efficiency": efficiency,
        "_recovery": recovery_factor,
    }

    if with_taxes:
        result["Taxes Paid"] = f"${total_taxes:,.0f}"

    return result


def composite_score(metrics: dict) -> float:
    """Compute a single composite score (0-100) from raw metrics.

    Weighted blend:
      30% - Risk-adjusted return (Sharpe)
      20% - Drawdown protection (smaller max DD is better)
      15% - CAGR
      15% - Sortino (downside risk)
      10% - Calmar
      10% - Efficiency (return per unit exposure)
    """
    # Normalize each metric to roughly 0-10 scale
    sharpe_score = min(max(metrics["_sharpe"], 0), 3) / 3 * 10
    dd_score = min(max(1 + metrics["_max_dd"], 0), 1) * 10  # -100% -> 0, 0% -> 10
    cagr_score = min(max(metrics["_cagr"], 0), 1) / 1 * 10  # cap at 100% CAGR
    sortino_score = min(max(metrics["_sortino"], 0), 5) / 5 * 10
    calmar_score = min(max(metrics["_calmar"], 0), 3) / 3 * 10
    eff_score = min(max(metrics["_efficiency"], 0), 1.5) / 1.5 * 10

    score = (
        0.30 * sharpe_score +
        0.20 * dd_score +
        0.15 * cagr_score +
        0.15 * sortino_score +
        0.10 * calmar_score +
        0.10 * eff_score
    )

    return round(score * 10, 1)  # scale to 0-100


def rank_strategies(results: dict[str, dict]) -> pd.DataFrame:
    """Take {strategy_name: metrics_dict} and return a ranked DataFrame."""
    rows = []
    for name, metrics in results.items():
        score = composite_score(metrics)
        row = {k: v for k, v in metrics.items() if not k.startswith("_")}
        row["Score"] = score
        row["Strategy"] = name
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.set_index("Strategy")
    df = df.sort_values("Score", ascending=False)

    # Move Score to first column
    cols = ["Score"] + [c for c in df.columns if c != "Score"]
    return df[cols]
