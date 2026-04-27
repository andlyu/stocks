#!/usr/bin/env python3
"""
Run the full integrated validation framework on all TQQQ strategies.

Tests each strategy with:
  1. Combinatorial Purged Cross-Validation (CPCV) — OOS Sharpe distribution
  2. Deflated Sharpe Ratio (DSR) — multiple testing correction
  3. Parameter Robustness — flat optima check (where applicable)

Uses the validation period (Nasdaq Composite 1971-2000) for CPCV,
then confirms on test period (QQQ 2000-present).

Usage:
    python run_validation.py
"""

import numpy as np
from data import fetch_validation_set, fetch_test_set
from strategies import STRATEGIES, QQQ_STRATEGIES
from scoring import evaluate
from validation import validate_strategy, print_validation_report


# Strategies that have tunable parameters and their ranges
PARAMETERIZED_STRATEGIES = {
    "Trailing Stop 15%": {
        "param_name": "stop_pct",
        "optimal": 0.15,
        "range": (0.05, 0.40),
    },
    "Drawdown Buyer (50%)": {
        "param_name": "threshold",
        "optimal": -0.50,
        "range": (-0.80, -0.20),
    },
}


def make_param_backtest_fn(strategy_module, strategy_name, data):
    """Create a backtest function that accepts params dict and returns Sharpe."""
    from strategies import (trailing_stop, drawdown_buyer, sma, ema, rsi, macd,
                            qqq_sma200, qqq_weekly_macd)

    tqqq = data["TQQQ"]
    close = tqqq["Close"]
    daily_ret = close.pct_change()

    def backtest(params):
        if strategy_name == "Trailing Stop 15%":
            signal = trailing_stop(data, stop_pct=params["stop_pct"])
        elif strategy_name == "Drawdown Buyer (50%)":
            signal = drawdown_buyer(data, threshold=params["threshold"])
        else:
            return 0.0

        position = signal.shift(1).reindex(daily_ret.index).fillna(0)
        strat_ret = (daily_ret * position).dropna()
        if strat_ret.std() == 0:
            return 0.0
        return (strat_ret.mean() / strat_ret.std()) * np.sqrt(252)

    return backtest


def run_on_period(period_name, data, strategies):
    """Run validation on all strategies for a given period."""
    n_total_strategies = len(strategies)

    print(f"\n{'#' * 90}")
    print(f"  VALIDATING ON: {period_name}")
    print(f"  Period: {data['TQQQ'].index[0].date()} to {data['TQQQ'].index[-1].date()}")
    print(f"  Trading days: {len(data['TQQQ'])}")
    print(f"  Total strategies tested: {n_total_strategies}")
    print(f"{'#' * 90}")

    results = []
    for name, fn in strategies.items():
        print(f"  Validating: {name}...", flush=True)

        # Set up parameter robustness if applicable
        param_fn = None
        opt_params = None
        p_ranges = None

        if name in PARAMETERIZED_STRATEGIES:
            info = PARAMETERIZED_STRATEGIES[name]
            param_fn = make_param_backtest_fn(None, name, data)
            opt_params = {info["param_name"]: info["optimal"]}
            p_ranges = {info["param_name"]: info["range"]}

        r = validate_strategy(
            name=name,
            strategy_fn=fn,
            data=data,
            n_strategies_tested=n_total_strategies,
            param_backtest_fn=param_fn,
            optimal_params=opt_params,
            param_ranges=p_ranges,
        )
        results.append(r)

    print_validation_report(results)
    return results


def main():
    print("=" * 90)
    print("  TQQQ INTEGRATED VALIDATION FRAMEWORK")
    print("  CPCV + Deflated Sharpe Ratio + Parameter Robustness")
    print("=" * 90)

    print("\nFetching data...")
    val_data = fetch_validation_set()
    test_data = fetch_test_set()

    # Run on validation period (1971-2000)
    val_results = run_on_period(
        "VALIDATION (Nasdaq Composite 1971-2000)",
        val_data, STRATEGIES
    )

    # Run on test period (2000-present)
    test_results = run_on_period(
        "TEST (QQQ 2000-present)",
        test_data, STRATEGIES
    )

    # Cross-period summary
    print(f"\n{'=' * 90}")
    print("  CROSS-PERIOD VERDICT SUMMARY")
    print(f"{'=' * 90}")
    print(f"\n  {'Strategy':<32} {'Val Verdict':<14} {'Test Verdict':<14} {'Val CPCV SR':>12} {'Test CPCV SR':>12}")
    print(f"  {'-'*32} {'-'*14} {'-'*14} {'-'*12} {'-'*12}")

    val_map = {r["name"]: r for r in val_results}
    test_map = {r["name"]: r for r in test_results}

    for name in STRATEGIES:
        v = val_map.get(name, {})
        t = test_map.get(name, {})
        v_verdict = v.get("verdict", "N/A")
        t_verdict = t.get("verdict", "N/A")
        v_sr = v.get("cpcv", {}).get("median_sharpe", 0)
        t_sr = t.get("cpcv", {}).get("median_sharpe", 0)

        # Both periods must pass for true confidence
        if v_verdict in ("ROBUST", "LIKELY REAL") and t_verdict in ("ROBUST", "LIKELY REAL"):
            combined = "VALIDATED"
        elif v_verdict in ("ROBUST", "LIKELY REAL") or t_verdict in ("ROBUST", "LIKELY REAL"):
            combined = "PARTIAL"
        else:
            combined = "FAILED"

        marker = {"VALIDATED": ">>", "PARTIAL": "> ", "FAILED": "  "}.get(combined, "  ")
        print(f"{marker}{name:<32} {v_verdict:<14} {t_verdict:<14} {v_sr:>12.3f} {t_sr:>12.3f}")

    print()
    print("  >> = VALIDATED (passes in both periods)")
    print("  >  = PARTIAL (passes in one period)")
    print("     = FAILED (fails in both periods)")
    print("=" * 90)


if __name__ == "__main__":
    main()
