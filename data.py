"""Fetch historical price data and simulate leveraged ETFs."""

import yfinance as yf
import pandas as pd
import numpy as np


def fetch(ticker: str, period: str = "max") -> pd.DataFrame:
    """Download daily OHLCV data and return a clean DataFrame."""
    df = yf.download(ticker, period=period, auto_adjust=True)
    df = df.droplevel("Ticker", axis=1) if isinstance(df.columns, pd.MultiIndex) else df
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df


def simulate_leveraged(base: pd.DataFrame, leverage: float = 3.0, expense_ratio: float = 0.0095) -> pd.DataFrame:
    """Simulate a leveraged ETF from base index daily returns.

    Models:
    - Nx daily return of base index
    - Daily expense ratio drag (annual ER / 252)
    """
    daily_expense = expense_ratio / 252
    base_ret = base["Close"].pct_change()
    leveraged_ret = base_ret * leverage - daily_expense

    price = pd.Series(index=base.index, dtype=float)
    price.iloc[0] = 10.0
    for i in range(1, len(price)):
        price.iloc[i] = price.iloc[i - 1] * (1 + leveraged_ret.iloc[i])

    sim = pd.DataFrame(index=base.index)
    sim["Close"] = price

    base_ratios = base[["Open", "High", "Low"]].div(base["Close"], axis=0)
    sim["Open"] = price * base_ratios["Open"]
    sim["High"] = price * base_ratios["High"]
    sim["Low"] = price * base_ratios["Low"]
    sim["Volume"] = base["Volume"]
    sim = sim[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return sim


def fetch_validation_set() -> dict[str, pd.DataFrame]:
    """Nasdaq Composite 1971-2000: the validation/development dataset.

    Simulates a 3x leveraged Nasdaq from composite daily returns.
    Uses ^VIX from 1990 onward (CBOE VIX starts 1990-01-02).
    """
    ixic = fetch("^IXIC", period="max")
    ixic = ixic.loc[:"2000-03-09"]  # cut before QQQ era

    sim_3x = simulate_leveraged(ixic, leverage=3.0)

    vix = fetch("^VIX", period="max")
    # VIX only starts ~1990, so for pre-1990 we'll synthesize from realized vol
    # For the VIX filter strategy, create a synthetic VIX from 30-day realized vol * 1.2
    log_ret = np.log(ixic["Close"] / ixic["Close"].shift(1))
    realized_vol_30 = log_ret.rolling(30).std() * np.sqrt(252) * 100
    synthetic_vix = pd.DataFrame(index=ixic.index)
    synthetic_vix["Close"] = realized_vol_30 * 1.2  # implied typically ~20% above realized
    synthetic_vix["Open"] = synthetic_vix["Close"]
    synthetic_vix["High"] = synthetic_vix["Close"] * 1.05
    synthetic_vix["Low"] = synthetic_vix["Close"] * 0.95
    synthetic_vix["Volume"] = 0

    # Use real VIX where available, synthetic before
    if len(vix) > 0:
        vix_cutoff = vix.index[0]
        combined_vix = pd.concat([
            synthetic_vix.loc[synthetic_vix.index < vix_cutoff],
            vix.loc[vix.index <= ixic.index[-1]],
        ])
    else:
        combined_vix = synthetic_vix

    # Yield curve: 3-month (^IRX) vs 10-year (^TNX)
    t3m = fetch("^IRX", period="max")
    t10y = fetch("^TNX", period="max")
    yield_spread = pd.DataFrame(index=ixic.index)
    # IRX is in percentage points, TNX is in percentage points
    t3m_aligned = t3m["Close"].reindex(ixic.index, method="ffill")
    t10y_aligned = t10y["Close"].reindex(ixic.index, method="ffill")
    yield_spread["Close"] = t10y_aligned - t3m_aligned  # positive = normal, negative = inverted
    yield_spread["Open"] = yield_spread["Close"]
    yield_spread["High"] = yield_spread["Close"]
    yield_spread["Low"] = yield_spread["Close"]
    yield_spread["Volume"] = 0
    yield_spread = yield_spread.dropna()

    common = sim_3x.index.intersection(ixic.index).intersection(combined_vix.index).intersection(yield_spread.index)
    return {
        "TQQQ": sim_3x.loc[common],
        "QQQ": ixic.loc[common],
        "VIX": combined_vix.loc[common],
        "YIELD_SPREAD": yield_spread.loc[common],
    }


def fetch_test_set() -> dict[str, pd.DataFrame]:
    """QQQ 2000-present: the test/confirmation dataset.

    Uses real TQQQ where available, simulated before that.
    """
    qqq = fetch("QQQ", period="max")
    vix = fetch("^VIX", period="max")
    real_tqqq = fetch("TQQQ", period="max")

    sim_tqqq = simulate_leveraged(qqq, leverage=3.0)

    # Splice: simulated before real TQQQ, real after
    tqqq_start = real_tqqq.index[0]
    tqqq = pd.concat([
        sim_tqqq.loc[sim_tqqq.index < tqqq_start],
        real_tqqq,
    ])

    # Yield curve: 3-month (^IRX) vs 10-year (^TNX)
    t3m = fetch("^IRX", period="max")
    t10y = fetch("^TNX", period="max")
    yield_spread = pd.DataFrame(index=qqq.index)
    t3m_aligned = t3m["Close"].reindex(qqq.index, method="ffill")
    t10y_aligned = t10y["Close"].reindex(qqq.index, method="ffill")
    yield_spread["Close"] = t10y_aligned - t3m_aligned
    yield_spread["Open"] = yield_spread["Close"]
    yield_spread["High"] = yield_spread["Close"]
    yield_spread["Low"] = yield_spread["Close"]
    yield_spread["Volume"] = 0
    yield_spread = yield_spread.dropna()

    common = tqqq.index.intersection(qqq.index).intersection(vix.index).intersection(yield_spread.index)
    return {
        "TQQQ": tqqq.loc[common],
        "QQQ": qqq.loc[common],
        "VIX": vix.loc[common],
        "YIELD_SPREAD": yield_spread.loc[common],
    }


def fetch_sp500_validation() -> dict[str, pd.DataFrame]:
    """S&P 500 1927-2000: long validation dataset.

    Simulates 3x leveraged S&P from daily returns.
    Covers Great Depression, WWII, every crash through dot-com.
    """
    sp500 = fetch("^GSPC", period="max")
    sp500 = sp500.loc[:"2000-03-09"]

    sim_3x = simulate_leveraged(sp500, leverage=3.0)

    # VIX: synthetic pre-1990, real after
    vix = fetch("^VIX", period="max")
    log_ret = np.log(sp500["Close"] / sp500["Close"].shift(1))
    realized_vol_30 = log_ret.rolling(30).std() * np.sqrt(252) * 100
    synthetic_vix = pd.DataFrame(index=sp500.index)
    synthetic_vix["Close"] = realized_vol_30 * 1.2
    synthetic_vix["Open"] = synthetic_vix["Close"]
    synthetic_vix["High"] = synthetic_vix["Close"] * 1.05
    synthetic_vix["Low"] = synthetic_vix["Close"] * 0.95
    synthetic_vix["Volume"] = 0

    if len(vix) > 0:
        vix_cutoff = vix.index[0]
        combined_vix = pd.concat([
            synthetic_vix.loc[synthetic_vix.index < vix_cutoff],
            vix.loc[vix.index <= sp500.index[-1]],
        ])
    else:
        combined_vix = synthetic_vix

    # Yield curve
    t3m = fetch("^IRX", period="max")
    t10y = fetch("^TNX", period="max")
    yield_spread = pd.DataFrame(index=sp500.index)
    t3m_aligned = t3m["Close"].reindex(sp500.index, method="ffill")
    t10y_aligned = t10y["Close"].reindex(sp500.index, method="ffill")
    yield_spread["Close"] = t10y_aligned - t3m_aligned
    yield_spread["Open"] = yield_spread["Close"]
    yield_spread["High"] = yield_spread["Close"]
    yield_spread["Low"] = yield_spread["Close"]
    yield_spread["Volume"] = 0
    yield_spread = yield_spread.dropna()

    common = sim_3x.index.intersection(sp500.index).intersection(combined_vix.index).intersection(yield_spread.index)
    return {
        "TQQQ": sim_3x.loc[common],
        "QQQ": sp500.loc[common],  # "QQQ" key = base index for strategy signals
        "VIX": combined_vix.loc[common],
        "YIELD_SPREAD": yield_spread.loc[common],
    }


def fetch_sp500_test() -> dict[str, pd.DataFrame]:
    """S&P 500 2000-present: test dataset.

    Uses real UPRO where available, simulated before that.
    """
    sp500 = fetch("^GSPC", period="max")
    sp500 = sp500.loc["2000-03-10":]

    sim_3x = simulate_leveraged(sp500, leverage=3.0)

    vix = fetch("^VIX", period="max")

    # Yield curve
    t3m = fetch("^IRX", period="max")
    t10y = fetch("^TNX", period="max")
    yield_spread = pd.DataFrame(index=sp500.index)
    t3m_aligned = t3m["Close"].reindex(sp500.index, method="ffill")
    t10y_aligned = t10y["Close"].reindex(sp500.index, method="ffill")
    yield_spread["Close"] = t10y_aligned - t3m_aligned
    yield_spread["Open"] = yield_spread["Close"]
    yield_spread["High"] = yield_spread["Close"]
    yield_spread["Low"] = yield_spread["Close"]
    yield_spread["Volume"] = 0
    yield_spread = yield_spread.dropna()

    common = sim_3x.index.intersection(sp500.index).intersection(vix.index).intersection(yield_spread.index)
    return {
        "TQQQ": sim_3x.loc[common],
        "QQQ": sp500.loc[common],
        "VIX": vix.loc[common],
        "YIELD_SPREAD": yield_spread.loc[common],
    }


def fetch_all() -> dict[str, pd.DataFrame]:
    """Combined full history: Nasdaq Composite (1971-2000) + QQQ (2000-present)."""
    val = fetch_validation_set()
    test = fetch_test_set()

    combined = {}
    for key in ["TQQQ", "QQQ", "VIX", "YIELD_SPREAD"]:
        combined[key] = pd.concat([val[key], test[key]])
        # Remove any duplicate dates
        combined[key] = combined[key][~combined[key].index.duplicated(keep="last")]
        combined[key] = combined[key].sort_index()

    return combined


if __name__ == "__main__":
    print("=== Validation Set (Nasdaq Composite 1971-2000) ===")
    val = fetch_validation_set()
    for name, df in val.items():
        print(f"  {name}: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")

    print("\n=== Test Set (QQQ 2000-present) ===")
    test = fetch_test_set()
    for name, df in test.items():
        print(f"  {name}: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")

    print("\n=== Combined ===")
    combined = fetch_all()
    for name, df in combined.items():
        print(f"  {name}: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")
