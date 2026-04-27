"""
Integrated Validation Framework for TQQQ Strategies.

Three layers of validation:
1. Combinatorial Purged Cross-Validation (CPCV) — multiple OOS backtest paths
2. Deflated Sharpe Ratio (DSR) — corrects for multiple testing bias
3. Parameter Robustness — checks if strategy sits on a flat optimum

Based on Marcos Lopez de Prado's "Advances in Financial Machine Learning".
"""

import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import norm, skew, kurtosis


# ══════════════════════════════════════════════════════════════════════════════
# 1. COMBINATORIAL PURGED CROSS-VALIDATION (CPCV)
# ══════════════════════════════════════════════════════════════════════════════

class CombinatorialPurgedCV:
    """
    CPCV splits time-series data into N groups, tests on all C(N,k)
    combinations, with purging and embargo to prevent data leakage.

    Produces multiple full backtest paths through the data.
    """

    def __init__(self, n_groups=6, k_test=2, purge_window=5, embargo_pct=0.01):
        self.n_groups = n_groups
        self.k_test = k_test
        self.purge_window = purge_window
        self.embargo_pct = embargo_pct

    def split(self, n_samples):
        """Yield (train_indices, test_indices) for each combination."""
        embargo_size = int(n_samples * self.embargo_pct)
        group_boundaries = np.array_split(np.arange(n_samples), self.n_groups)

        for test_combo in combinations(range(self.n_groups), self.k_test):
            test_idx = np.concatenate([group_boundaries[g] for g in test_combo])
            train_idx = np.concatenate(
                [group_boundaries[g] for g in range(self.n_groups) if g not in test_combo]
            )

            test_min, test_max = test_idx.min(), test_idx.max()

            # Purge: remove training samples whose forward window leaks into test
            purge_mask = (
                (train_idx < test_max) &
                (train_idx + self.purge_window > test_min)
            )
            train_idx = train_idx[~purge_mask]

            # Embargo: remove training samples right after each test group
            if embargo_size > 0:
                embargo_mask = np.zeros(len(train_idx), dtype=bool)
                for g in test_combo:
                    group_end = group_boundaries[g][-1]
                    embargo_mask |= (
                        (train_idx >= group_end + 1) &
                        (train_idx <= group_end + embargo_size)
                    )
                train_idx = train_idx[~embargo_mask]

            yield train_idx, test_idx, test_combo

    @property
    def n_splits(self):
        from math import comb
        return comb(self.n_groups, self.k_test)

    @property
    def n_paths(self):
        from math import comb
        return comb(self.n_groups - 1, self.k_test - 1)


def run_cpcv(strategy_fn, data, n_groups=6, k_test=2, purge_window=5, embargo_pct=0.01):
    """
    Run a strategy through CPCV and return OOS Sharpe ratios per split.

    The strategy is evaluated on each test fold using the full data
    (strategies use indicators like 200-day SMA that need history),
    but performance is only measured on the test period.

    Args:
        strategy_fn: Function(data_dict) -> signal Series
        data: Dict with 'TQQQ', 'QQQ', 'VIX', 'YIELD_SPREAD' DataFrames
        n_groups: Number of time groups
        k_test: Number of test groups per split

    Returns:
        Dict with OOS Sharpe distribution, per-split results, etc.
    """
    tqqq = data["TQQQ"]
    close = tqqq["Close"]
    daily_ret = close.pct_change()
    n = len(tqqq)

    cpcv = CombinatorialPurgedCV(n_groups, k_test, purge_window, embargo_pct)

    # Generate signal once on full data (strategies need full history for indicators)
    full_signal = strategy_fn(data)
    position = full_signal.shift(1).reindex(daily_ret.index).fillna(0)
    strat_ret = (daily_ret * position).dropna()

    split_results = []
    for train_idx, test_idx, test_combo in cpcv.split(n):
        # Get returns for test period only
        test_dates = tqqq.index[test_idx]
        test_returns = strat_ret.reindex(test_dates).dropna()

        if len(test_returns) < 20:
            continue

        # Sharpe on this test fold
        sr = (test_returns.mean() / test_returns.std()) * np.sqrt(252) if test_returns.std() > 0 else 0

        # Max drawdown on this fold
        eq = (1 + test_returns).cumprod()
        dd = (eq - eq.cummax()) / eq.cummax()
        max_dd = dd.min()

        # Total return
        total_ret = eq.iloc[-1] - 1

        split_results.append({
            "test_groups": test_combo,
            "sharpe": sr,
            "total_return": total_ret,
            "max_drawdown": max_dd,
            "n_days": len(test_returns),
        })

    if not split_results:
        return {"oos_sharpes": [], "median_sharpe": 0, "std_sharpe": 0, "splits": []}

    oos_sharpes = [r["sharpe"] for r in split_results]
    oos_returns = [r["total_return"] for r in split_results]
    oos_drawdowns = [r["max_drawdown"] for r in split_results]

    return {
        "oos_sharpes": oos_sharpes,
        "median_sharpe": np.median(oos_sharpes),
        "mean_sharpe": np.mean(oos_sharpes),
        "std_sharpe": np.std(oos_sharpes),
        "min_sharpe": np.min(oos_sharpes),
        "max_sharpe": np.max(oos_sharpes),
        "median_return": np.median(oos_returns),
        "median_drawdown": np.median(oos_drawdowns),
        "n_splits": len(split_results),
        "n_paths": cpcv.n_paths,
        "splits": split_results,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. DEFLATED SHARPE RATIO (DSR)
# ══════════════════════════════════════════════════════════════════════════════

def expected_max_sharpe(n_trials, sharpe_std, mean_sharpe=0.0):
    """Expected maximum Sharpe from N independent trials under the null.

    Bailey & Lopez de Prado (2014) approximation.
    """
    gamma = 0.5772156649015329  # Euler-Mascheroni constant
    e = np.e

    if n_trials <= 1:
        return mean_sharpe

    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * e))

    return mean_sharpe + sharpe_std * ((1 - gamma) * z1 + gamma * z2)


def deflated_sharpe_ratio(observed_sr, returns, n_trials, annualization=252):
    """
    Compute the Deflated Sharpe Ratio.

    Args:
        observed_sr: Annualized Sharpe ratio of the best strategy.
        returns: Daily return series of that strategy (array-like).
        n_trials: Total number of strategies/parameter combos tested.
        annualization: Trading days per year.

    Returns:
        (dsr_pvalue, expected_max_sr_annualized)
    """
    returns = np.asarray(returns, dtype=float)
    returns = returns[~np.isnan(returns)]
    T = len(returns)

    if T < 10:
        return 0.0, 0.0

    # De-annualize
    sr = observed_sr / np.sqrt(annualization)

    # Moments
    gamma_3 = skew(returns)
    gamma_4 = kurtosis(returns, fisher=False)  # non-excess (normal = 3)

    # Variance of the SR estimator (Lo 2002)
    var_sr = (1.0 / (T - 1)) * (
        1 - gamma_3 * sr + ((gamma_4 - 1) / 4.0) * sr ** 2
    )
    std_sr = np.sqrt(max(var_sr, 1e-12))

    # Expected max SR under null
    sr0 = expected_max_sharpe(n_trials, std_sr, mean_sharpe=0.0)

    # DSR statistic
    denom = np.sqrt(max(1 - gamma_3 * sr + ((gamma_4 - 1) / 4.0) * sr ** 2, 1e-12))
    numerator = (sr - sr0) * np.sqrt(T - 1)
    dsr = norm.cdf(numerator / denom)

    sr0_annual = sr0 * np.sqrt(annualization)
    return dsr, sr0_annual


# ══════════════════════════════════════════════════════════════════════════════
# 3. PARAMETER ROBUSTNESS (Flat Optima / SAM-inspired)
# ══════════════════════════════════════════════════════════════════════════════

def parameter_robustness(backtest_fn, optimal_params, param_ranges,
                         perturbation_pcts=None):
    """
    Test if a strategy's performance is robust to parameter perturbation.

    Args:
        backtest_fn: Function(params_dict) -> sharpe_ratio (float)
        optimal_params: Dict of optimal parameter values.
        param_ranges: Dict of param_name -> (min_val, max_val) constraints.
        perturbation_pcts: List of perturbation sizes (default [0.05, 0.10, 0.15, 0.20])

    Returns:
        Dict with flatness metrics.
    """
    if perturbation_pcts is None:
        perturbation_pcts = [0.05, 0.10, 0.15, 0.20]

    optimal_sr = backtest_fn(optimal_params)

    per_param = {}
    all_neighborhood_sharpes = [optimal_sr]

    for pname, (pmin, pmax) in param_ranges.items():
        p_star = optimal_params[pname]
        sharpes = []

        for pct in perturbation_pcts:
            for sign in [-1, 1]:
                p_new = p_star * (1 + sign * pct)
                p_new = max(pmin, min(pmax, p_new))  # clamp
                if p_new == p_star:
                    continue
                params = dict(optimal_params)
                params[pname] = p_new
                sr = backtest_fn(params)
                sharpes.append(sr)
                all_neighborhood_sharpes.append(sr)

        if sharpes:
            sharpes = np.array(sharpes)
            flatness = np.mean(sharpes) / optimal_sr if optimal_sr != 0 else 0
            cv = np.std(sharpes) / np.mean(sharpes) if np.mean(sharpes) != 0 else np.inf
            per_param[pname] = {
                "flatness": round(flatness, 3),
                "cv": round(cv, 3),
                "min_sr": round(np.min(sharpes), 3),
                "max_sr": round(np.max(sharpes), 3),
                "mean_sr": round(np.mean(sharpes), 3),
            }

    all_neighborhood_sharpes = np.array(all_neighborhood_sharpes)

    # Fraction surviving: SR > 50% of optimal
    surviving_50 = np.mean(all_neighborhood_sharpes > 0.5 * optimal_sr) if optimal_sr > 0 else 0
    # PSS: fraction with SR > 70% of optimal
    pss = np.mean(all_neighborhood_sharpes > 0.7 * optimal_sr) if optimal_sr > 0 else 0
    # Neighborhood CV
    ncv = (np.std(all_neighborhood_sharpes) / np.mean(all_neighborhood_sharpes)
           if np.mean(all_neighborhood_sharpes) != 0 else np.inf)

    return {
        "optimal_sharpe": round(optimal_sr, 3),
        "per_param": per_param,
        "neighborhood_cv": round(ncv, 3),
        "fraction_surviving_50": round(surviving_50, 3),
        "pss_70": round(pss, 3),
        "n_configs_tested": len(all_neighborhood_sharpes),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. FULL VALIDATION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def validate_strategy(name, strategy_fn, data, n_strategies_tested,
                      param_backtest_fn=None, optimal_params=None,
                      param_ranges=None):
    """
    Run the full validation pipeline on a single strategy.

    Args:
        name: Strategy name
        strategy_fn: Function(data) -> signal Series
        data: Dict of DataFrames
        n_strategies_tested: Total number of strategies tested (for DSR)
        param_backtest_fn: Optional function(params) -> sharpe for robustness
        optimal_params: Optional dict of params for robustness
        param_ranges: Optional dict of param constraints for robustness

    Returns:
        Dict of validation results with pass/fail verdicts.
    """
    tqqq = data["TQQQ"]
    close = tqqq["Close"]
    daily_ret = close.pct_change()

    # Generate full-sample signal and returns
    signal = strategy_fn(data)
    position = signal.shift(1).reindex(daily_ret.index).fillna(0)
    strat_ret = (daily_ret * position).dropna()
    full_sharpe = (strat_ret.mean() / strat_ret.std()) * np.sqrt(252) if strat_ret.std() > 0 else 0

    results = {"name": name, "full_sample_sharpe": round(full_sharpe, 3)}

    # --- CPCV ---
    cpcv_result = run_cpcv(strategy_fn, data, n_groups=6, k_test=2)
    results["cpcv"] = {
        "median_sharpe": round(cpcv_result["median_sharpe"], 3),
        "mean_sharpe": round(cpcv_result["mean_sharpe"], 3),
        "std_sharpe": round(cpcv_result["std_sharpe"], 3),
        "min_sharpe": round(cpcv_result["min_sharpe"], 3),
        "max_sharpe": round(cpcv_result["max_sharpe"], 3),
        "n_splits": cpcv_result["n_splits"],
        "pass": cpcv_result["median_sharpe"] > 0.5,
    }

    # --- DSR ---
    dsr_pval, sr0 = deflated_sharpe_ratio(
        full_sharpe, strat_ret.values, n_strategies_tested
    )
    results["dsr"] = {
        "p_value": round(dsr_pval, 4),
        "expected_max_sr": round(sr0, 3),
        "observed_sr": round(full_sharpe, 3),
        "n_trials": n_strategies_tested,
        "pass": dsr_pval > 0.95,
    }

    # --- Parameter robustness (if applicable) ---
    if param_backtest_fn and optimal_params and param_ranges:
        rob = parameter_robustness(param_backtest_fn, optimal_params, param_ranges)
        results["robustness"] = {
            **rob,
            "pass_cv": rob["neighborhood_cv"] < 0.2,
            "pass_pss": rob["pss_70"] > 0.8,
        }
    else:
        results["robustness"] = None

    # --- Overall verdict ---
    checks = [
        results["cpcv"]["pass"],
        results["dsr"]["pass"],
    ]
    if results["robustness"]:
        checks.append(results["robustness"]["pass_pss"])

    n_pass = sum(checks)
    n_total = len(checks)

    if n_pass == n_total:
        verdict = "ROBUST"
    elif n_pass >= n_total - 1:
        verdict = "LIKELY REAL"
    elif n_pass >= 1:
        verdict = "SUSPECT"
    else:
        verdict = "OVERFIT"

    results["verdict"] = verdict
    results["checks_passed"] = f"{n_pass}/{n_total}"

    return results


def print_validation_report(results_list):
    """Pretty-print validation results for all strategies."""
    print()
    print("=" * 90)
    print("  INTEGRATED VALIDATION REPORT")
    print("  CPCV (6 groups, k=2) | Deflated Sharpe Ratio | Parameter Robustness")
    print("=" * 90)

    for r in sorted(results_list, key=lambda x: x["cpcv"]["median_sharpe"], reverse=True):
        name = r["name"]
        v = r["verdict"]
        c = r["cpcv"]
        d = r["dsr"]

        verdict_color = {
            "ROBUST": "***", "LIKELY REAL": "**", "SUSPECT": "*", "OVERFIT": ""
        }.get(v, "")

        print(f"\n  {verdict_color}{name}{verdict_color}")
        print(f"  Verdict: {v} ({r['checks_passed']} checks passed)")
        print(f"    Full-sample Sharpe: {r['full_sample_sharpe']}")
        print(f"    CPCV OOS Sharpe:    median={c['median_sharpe']}  "
              f"std={c['std_sharpe']}  range=[{c['min_sharpe']}, {c['max_sharpe']}]  "
              f"({c['n_splits']} splits)  {'PASS' if c['pass'] else 'FAIL'}")
        print(f"    DSR:                p={d['p_value']}  "
              f"observed={d['observed_sr']}  expected_max={d['expected_max_sr']}  "
              f"(N={d['n_trials']} trials)  {'PASS' if d['pass'] else 'FAIL'}")

        if r["robustness"]:
            rob = r["robustness"]
            print(f"    Robustness:         CV={rob['neighborhood_cv']}  "
                  f"PSS={rob['pss_70']}  surviving={rob['fraction_surviving_50']}  "
                  f"({'PASS' if rob['pass_pss'] else 'FAIL'})")
            for pname, stats in rob["per_param"].items():
                print(f"      {pname}: flatness={stats['flatness']}  "
                      f"SR range=[{stats['min_sr']}, {stats['max_sr']}]")

    print()
    print("-" * 90)
    print("  Decision criteria:")
    print("    CPCV: median OOS Sharpe > 0.5")
    print("    DSR:  p-value > 0.95 (survives multiple testing correction)")
    print("    Robustness: PSS > 0.8 (>80% of neighbors retain 70%+ of peak Sharpe)")
    print("=" * 90)
