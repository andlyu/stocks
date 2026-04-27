#!/usr/bin/env python3
"""
TQQQ Strategy Evaluator

Runs strategies on two independent periods, with and without taxes.
Includes QQQ (unleveraged) as a reference baseline.

Usage:
    python main.py
"""

from data import fetch_validation_set, fetch_test_set
from strategies import STRATEGIES, QQQ_STRATEGIES
from scoring import evaluate, composite_score, rank_strategies


def run_period(name: str, data: dict, with_taxes: bool = False) -> dict:
    """Run all strategies on a dataset and print results."""
    tqqq = data["TQQQ"]
    tax_label = " (after tax)" if with_taxes else " (pre-tax)"
    print(f"\n{'=' * 80}")
    print(f"  {name}{tax_label}")
    print(f"{'=' * 80}")
    print(f"  Period: {tqqq.index[0].date()} to {tqqq.index[-1].date()}")
    if with_taxes:
        print(f"  Tax rates: 37% short-term (<1yr), 20% long-term (>=1yr)")

    results = {}

    # TQQQ strategies
    for sname, strategy_fn in STRATEGIES.items():
        signal = strategy_fn(data)
        metrics = evaluate(signal, tqqq, with_taxes=with_taxes)
        results[sname] = metrics

    # QQQ (unleveraged) strategies — evaluated against QQQ prices
    for sname, strategy_fn in QQQ_STRATEGIES.items():
        signal = strategy_fn(data)
        metrics = evaluate(signal, data["QQQ"], with_taxes=with_taxes)
        results[sname] = metrics

    df = rank_strategies(results)

    print()
    for i, (sname, row) in enumerate(df.iterrows(), 1):
        taxes_str = f"   Tax:{results[sname].get('Taxes Paid', 'N/A')}" if with_taxes else ""
        print(f"  {i:>2}. {sname:<32} Score: {row['Score']:>5}  CAGR: {row['CAGR']:>7}  MaxDD: {row['Max Drawdown']:>8}  Sharpe: {row['Sharpe']:>5}{taxes_str}")

    return results


def main():
    print("=" * 80)
    print("TQQQ STRATEGY EVALUATOR — PRE-TAX vs AFTER-TAX")
    print("=" * 80)

    print("\nFetching data...")
    test_data = fetch_test_set()

    # --- Pre-tax ---
    pretax = run_period("QQQ 2000-present", test_data, with_taxes=False)

    # --- After-tax ---
    aftertax = run_period("QQQ 2000-present", test_data, with_taxes=True)

    # --- Side-by-side comparison ---
    all_strategies = {**STRATEGIES, **QQQ_STRATEGIES}
    print(f"\n{'=' * 80}")
    print("  TAX IMPACT COMPARISON (2000-present)")
    print(f"{'=' * 80}")
    print(f"\n  {'Strategy':<32} {'Pre-Tax':>10} {'After-Tax':>11} {'Tax Drag':>9} {'Pre CAGR':>9} {'Post CAGR':>10}")
    print(f"  {'-'*32} {'-'*10} {'-'*11} {'-'*9} {'-'*9} {'-'*10}")

    for sname in all_strategies:
        pre_score = composite_score(pretax[sname])
        post_score = composite_score(aftertax[sname])
        drag = post_score - pre_score
        pre_cagr = pretax[sname]["CAGR"]
        post_cagr = aftertax[sname]["CAGR"]
        print(f"  {sname:<32} {pre_score:>10.1f} {post_score:>11.1f} {drag:>+9.1f} {pre_cagr:>9} {post_cagr:>10}")

    print()


if __name__ == "__main__":
    main()
