#!/usr/bin/env python3
"""
Run all strategies on S&P 500 (3x simulated).
Train+Val: 1927-2000 with CPCV
Test: 2000-present

Same strategies, different market — does it generalize?
"""

import numpy as np
from data import fetch_sp500_validation, fetch_sp500_test
from strategies import get_strategies, get_unleveraged_strategies
from scoring import evaluate, composite_score
from validation import validate_strategy, print_validation_report


def main():
    print("=" * 90)
    print("  S&P 500 (3x SIMULATED) — STRATEGY EVALUATION")
    print("  Val: 1927-2000 (73 years!) | Test: 2000-present")
    print("=" * 90)

    print("\nFetching S&P 500 data...")
    val_data = fetch_sp500_validation()
    test_data = fetch_sp500_test()

    tqqq_v = val_data["TQQQ"]
    tqqq_t = test_data["TQQQ"]
    print(f"  Val:  {tqqq_v.index[0].date()} to {tqqq_v.index[-1].date()} ({len(tqqq_v)} days)")
    print(f"  Test: {tqqq_t.index[0].date()} to {tqqq_t.index[-1].date()} ({len(tqqq_t)} days)")

    # ── Simple CAGR comparison (pre-tax and after-tax) ──
    print(f"\n{'=' * 90}")
    print(f"  CAGR COMPARISON: S&P 500 3x")
    print(f"{'=' * 90}")
    print(f"\n  {'Strategy':<33} {'Val CAGR':>9} {'Val(tax)':>9} {'Test CAGR':>10} {'Test(tax)':>10}")
    print(f"  {'-'*33} {'-'*9} {'-'*9} {'-'*10} {'-'*10}")

    for name, fn in STRATEGIES.items():
        sv = fn(val_data)
        st = fn(test_data)
        vp = evaluate(sv, val_data["TQQQ"])["_cagr"] * 100
        vt = evaluate(sv, val_data["TQQQ"], with_taxes=True)["_cagr"] * 100
        tp = evaluate(st, test_data["TQQQ"])["_cagr"] * 100
        tt = evaluate(st, test_data["TQQQ"], with_taxes=True)["_cagr"] * 100
        print(f"  {name:<33} {vp:>8.1f}% {vt:>8.1f}% {tp:>9.1f}% {tt:>9.1f}%")

    # QQQ (S&P 500 unleveraged) baseline
    for name, fn in QQQ_STRATEGIES.items():
        sv = fn(val_data)
        st = fn(test_data)
        vp = evaluate(sv, val_data["QQQ"])["_cagr"] * 100
        tp = evaluate(st, test_data["QQQ"])["_cagr"] * 100
        print(f"  {name:<33} {vp:>8.1f}% {vp:>8.1f}% {tp:>9.1f}% {tp:>9.1f}%")

    # ── Correlations ──
    val_pre = []
    val_tax = []
    test_pre = []
    test_tax = []
    for name, fn in STRATEGIES.items():
        sv = fn(val_data)
        st = fn(test_data)
        val_pre.append(evaluate(sv, val_data["TQQQ"])["_cagr"] * 100)
        val_tax.append(evaluate(sv, val_data["TQQQ"], with_taxes=True)["_cagr"] * 100)
        test_pre.append(evaluate(st, test_data["TQQQ"])["_cagr"] * 100)
        test_tax.append(evaluate(st, test_data["TQQQ"], with_taxes=True)["_cagr"] * 100)

    val_pre = np.array(val_pre)
    val_tax = np.array(val_tax)
    test_pre = np.array(test_pre)
    test_tax = np.array(test_tax)

    print(f"\n  Correlations (S&P 500 3x):")
    print(f"    Val CAGR(pre)  vs Test CAGR(pre):   {np.corrcoef(val_pre, test_pre)[0,1]:+.3f}")
    print(f"    Val CAGR(tax)  vs Test CAGR(tax):   {np.corrcoef(val_tax, test_tax)[0,1]:+.3f}")
    print(f"    Val CAGR(pre)  vs Test CAGR(tax):   {np.corrcoef(val_pre, test_tax)[0,1]:+.3f}")

    # ── CPCV Validation ──
    print(f"\n{'=' * 90}")
    print("  CPCV VALIDATION ON S&P 500 (1927-2000, 73 years)")
    print(f"{'=' * 90}")

    n_strats = len(STRATEGIES)
    val_results = []
    for name, fn in STRATEGIES.items():
        print(f"  Validating: {name}...", flush=True)
        r = validate_strategy(name, fn, val_data, n_strats)
        val_results.append(r)

    print_validation_report(val_results)

    # ── Test period validation ──
    print(f"\n{'=' * 90}")
    print("  CPCV VALIDATION ON S&P 500 (2000-present)")
    print(f"{'=' * 90}")

    test_results = []
    for name, fn in STRATEGIES.items():
        print(f"  Validating: {name}...", flush=True)
        r = validate_strategy(name, fn, test_data, n_strats)
        test_results.append(r)

    print_validation_report(test_results)

    # ── Cross-period summary ──
    val_map = {r["name"]: r for r in val_results}
    test_map = {r["name"]: r for r in test_results}

    print(f"\n{'=' * 90}")
    print("  CROSS-PERIOD VERDICT (S&P 500)")
    print(f"{'=' * 90}")
    print(f"\n  {'Strategy':<33} {'Val':<12} {'Test':<12} {'Val SR':>8} {'Test SR':>8}")
    print(f"  {'-'*33} {'-'*12} {'-'*12} {'-'*8} {'-'*8}")

    for name in STRATEGIES:
        v = val_map.get(name, {})
        t = test_map.get(name, {})
        vv = v.get("verdict", "N/A")
        tv = t.get("verdict", "N/A")
        vs = v.get("cpcv", {}).get("median_sharpe", 0)
        ts = t.get("cpcv", {}).get("median_sharpe", 0)

        if vv in ("ROBUST", "LIKELY REAL") and tv in ("ROBUST", "LIKELY REAL"):
            marker = ">>"
        elif vv in ("ROBUST", "LIKELY REAL") or tv in ("ROBUST", "LIKELY REAL"):
            marker = "> "
        else:
            marker = "  "
        print(f"{marker}{name:<33} {vv:<12} {tv:<12} {vs:>8.3f} {ts:>8.3f}")

    print()
    print("  >> = VALIDATED | > = PARTIAL | (blank) = FAILED")
    print("=" * 90)


if __name__ == "__main__":
    main()
