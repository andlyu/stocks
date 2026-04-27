"""
Buy/sell signal strategies for TQQQ timing.

Each strategy is a function that takes the data dict and returns a DataFrame
with columns: 'signal' (1 = buy/hold, 0 = cash/out) indexed by date.
The signal on date D means: at close of D, be in that position for the next day.
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Return (macd_line, signal_line, histogram)."""
    fast_ema = ema(series, fast)
    slow_ema = ema(series, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


# ---------------------------------------------------------------------------
# Strategy: Buy and Hold (baseline)
# ---------------------------------------------------------------------------

def buy_and_hold(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Always in. This is the baseline to beat."""
    close = data["TQQQ"]["Close"]
    return pd.Series(1, index=close.index, name="signal")


# ---------------------------------------------------------------------------
# Strategy: QQQ 200-day SMA crossover
# ---------------------------------------------------------------------------

def qqq_sma200(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Buy TQQQ when QQQ is above its 200-day SMA, sell when below."""
    qqq_close = data["QQQ"]["Close"]
    ma = sma(qqq_close, 200)
    signal = (qqq_close > ma).astype(int)
    signal.name = "signal"
    return signal.reindex(data["TQQQ"].index, method="ffill").fillna(0).astype(int)


# ---------------------------------------------------------------------------
# Strategy: QQQ 50/200 Golden Cross / Death Cross
# ---------------------------------------------------------------------------

def qqq_golden_cross(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Buy when QQQ 50-day SMA > 200-day SMA, sell on death cross."""
    qqq_close = data["QQQ"]["Close"]
    ma50 = sma(qqq_close, 50)
    ma200 = sma(qqq_close, 200)
    signal = (ma50 > ma200).astype(int)
    signal.name = "signal"
    return signal.reindex(data["TQQQ"].index, method="ffill").fillna(0).astype(int)


# ---------------------------------------------------------------------------
# Strategy: Weekly MACD on QQQ
# ---------------------------------------------------------------------------

def qqq_weekly_macd(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Buy TQQQ when QQQ weekly MACD > 0, sell when it crosses below."""
    qqq_close = data["QQQ"]["Close"]
    # Resample to weekly
    weekly = qqq_close.resample("W-FRI").last().dropna()
    macd_line, signal_line, _ = macd(weekly, 12, 26, 9)
    weekly_signal = (macd_line > 0).astype(int)
    # Forward-fill to daily
    daily_signal = weekly_signal.reindex(data["TQQQ"].index, method="ffill").fillna(0).astype(int)
    daily_signal.name = "signal"
    return daily_signal


# ---------------------------------------------------------------------------
# Strategy: RSI mean-reversion (buy oversold, sell overbought)
# ---------------------------------------------------------------------------

def tqqq_rsi(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Buy when TQQQ RSI(14) < 30, sell when RSI > 70. Hold between."""
    close = data["TQQQ"]["Close"]
    r = rsi(close, 14)
    signal = pd.Series(np.nan, index=close.index)
    signal[r < 30] = 1  # buy
    signal[r > 70] = 0  # sell
    signal = signal.ffill().fillna(0).astype(int)
    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: RSI + trend filter (only buy oversold in uptrends)
# ---------------------------------------------------------------------------

def rsi_with_trend(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Buy when RSI<30 AND QQQ above 200-SMA. Sell when RSI>70 or QQQ<200-SMA."""
    qqq_close = data["QQQ"]["Close"]
    tqqq_close = data["TQQQ"]["Close"]
    ma200 = sma(qqq_close, 200)
    uptrend = (qqq_close > ma200).reindex(tqqq_close.index, method="ffill").fillna(False)
    r = rsi(tqqq_close, 14)

    signal = pd.Series(np.nan, index=tqqq_close.index)
    signal[(r < 30) & uptrend] = 1
    signal[(r > 70) | ~uptrend] = 0
    signal = signal.ffill().fillna(0).astype(int)
    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: VIX filter (implied vol > realized vol)
# ---------------------------------------------------------------------------

def vix_filter(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Buy TQQQ when VIX (implied vol) > QQQ 10-day realized vol. Sell otherwise."""
    qqq_close = data["QQQ"]["Close"]
    vix_close = data["VIX"]["Close"]

    # Realized vol: annualized 10-day standard deviation of log returns
    log_ret = np.log(qqq_close / qqq_close.shift(1))
    realized_vol = log_ret.rolling(10).std() * np.sqrt(252) * 100  # as percentage

    signal = (vix_close > realized_vol).astype(int)
    signal = signal.reindex(data["TQQQ"].index, method="ffill").fillna(0).astype(int)
    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Drawdown-based buying (buy after large TQQQ drawdowns)
# ---------------------------------------------------------------------------

def drawdown_buyer(data: dict[str, pd.DataFrame], threshold: float = -0.50) -> pd.Series:
    """Buy when TQQQ is >50% below its all-time high. Sell after 100% gain from entry."""
    close = data["TQQQ"]["Close"]
    running_max = close.cummax()
    drawdown = (close - running_max) / running_max

    signal = pd.Series(0, index=close.index)
    in_position = False
    entry_price = 0.0

    for i in range(len(close)):
        if not in_position:
            if drawdown.iloc[i] <= threshold:
                in_position = True
                entry_price = close.iloc[i]
                signal.iloc[i] = 1
            else:
                signal.iloc[i] = 0
        else:
            if close.iloc[i] >= entry_price * 2.0:  # 100% gain -> take profit
                in_position = False
                signal.iloc[i] = 0
            else:
                signal.iloc[i] = 1

    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Trailing stop (15% from peak while in position)
# ---------------------------------------------------------------------------

def trailing_stop(data: dict[str, pd.DataFrame], stop_pct: float = 0.15) -> pd.Series:
    """Always in, but sell when TQQQ drops 15% from its in-position high.
    Re-enter when QQQ crosses above 200-day SMA."""
    tqqq_close = data["TQQQ"]["Close"]
    qqq_close = data["QQQ"]["Close"]
    ma200 = sma(qqq_close, 200)
    uptrend = (qqq_close > ma200).reindex(tqqq_close.index, method="ffill").fillna(False)

    signal = pd.Series(0, index=tqqq_close.index)
    in_position = True
    peak = tqqq_close.iloc[0]

    for i in range(len(tqqq_close)):
        price = tqqq_close.iloc[i]
        if in_position:
            peak = max(peak, price)
            if price <= peak * (1 - stop_pct):
                in_position = False
                signal.iloc[i] = 0
            else:
                signal.iloc[i] = 1
        else:
            if uptrend.iloc[i]:
                in_position = True
                peak = price
                signal.iloc[i] = 1
            else:
                signal.iloc[i] = 0

    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Composite (SMA200 trend + weekly MACD + RSI confirmation)
# ---------------------------------------------------------------------------

def composite(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Multi-signal approach:
    - Must have QQQ > 200-day SMA (trend gate)
    - Weekly MACD > 0 (momentum confirmation)
    - RSI < 70 (not overbought)
    All three must agree to be in."""
    trend = qqq_sma200(data)
    momentum = qqq_weekly_macd(data)
    tqqq_close = data["TQQQ"]["Close"]
    r = rsi(tqqq_close, 14)
    not_overbought = (r < 70).astype(int)

    signal = (trend & momentum & not_overbought).astype(int)
    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Yield Curve Inversion Exit
# ---------------------------------------------------------------------------

def yield_curve_inversion(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Exit TQQQ when yield curve is inverted (3M > 10Y) for 63+ days.
    Re-enter when spread is positive for 63+ days."""
    spread = data["YIELD_SPREAD"]["Close"]
    smoothed = spread.rolling(10).mean()  # smooth noise

    signal = pd.Series(np.nan, index=spread.index)
    inverted_days = 0
    normal_days = 0
    in_position = True

    for i in range(len(smoothed)):
        if pd.isna(smoothed.iloc[i]):
            signal.iloc[i] = 1
            continue

        if smoothed.iloc[i] < 0:
            inverted_days += 1
            normal_days = 0
        else:
            normal_days += 1
            inverted_days = 0

        if in_position and inverted_days >= 63:
            in_position = False
        elif not in_position and normal_days >= 63:
            in_position = True

        signal.iloc[i] = 1 if in_position else 0

    signal.name = "signal"
    return signal.fillna(1).astype(int)


# ---------------------------------------------------------------------------
# Strategy: Yield Curve Un-Inversion Exit (strongest evidence)
# ---------------------------------------------------------------------------

def yield_curve_uninversion(data: dict[str, pd.DataFrame]) -> pd.Series:
    """The key signal: exit when the curve UN-INVERTS after being inverted 63+ days.
    This is when recessions actually start.
    Re-enter when QQQ > 200-day SMA AND spread > +1.0%."""
    spread = data["YIELD_SPREAD"]["Close"]
    smoothed = spread.rolling(10).mean()
    qqq_close = data["QQQ"]["Close"]
    ma200 = sma(qqq_close, 200)

    signal = pd.Series(1, index=spread.index)
    was_inverted_long = False
    inverted_streak = 0
    in_position = True

    for i in range(len(smoothed)):
        if pd.isna(smoothed.iloc[i]) or pd.isna(ma200.iloc[i] if i < len(ma200) else None):
            signal.iloc[i] = 1
            continue

        s = smoothed.iloc[i]

        # Track inversion duration
        if s < 0:
            inverted_streak += 1
            if inverted_streak >= 63:
                was_inverted_long = True
        else:
            if was_inverted_long and s > 0:
                # UN-INVERSION after prolonged inversion -> EXIT
                in_position = False
                was_inverted_long = False
            inverted_streak = 0

        # Re-entry: QQQ above 200 SMA AND spread > +1.0%
        if not in_position:
            qqq_idx = qqq_close.index.get_indexer([spread.index[i]], method="nearest")[0]
            if qqq_idx < len(qqq_close) and qqq_idx < len(ma200):
                if qqq_close.iloc[qqq_idx] > ma200.iloc[qqq_idx] and s > 1.0:
                    in_position = True

        signal.iloc[i] = 1 if in_position else 0

    signal.name = "signal"
    return signal.astype(int)


# ---------------------------------------------------------------------------
# Strategy: Yield Curve + SMA200 Gate
# ---------------------------------------------------------------------------

def yield_curve_sma(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Only hold TQQQ when BOTH QQQ > 200-day SMA AND yield spread > 0."""
    spread = data["YIELD_SPREAD"]["Close"]
    smoothed = spread.rolling(10).mean()
    qqq_close = data["QQQ"]["Close"]
    ma200 = sma(qqq_close, 200)

    trend_ok = (qqq_close > ma200).reindex(spread.index, method="ffill").fillna(False)
    curve_ok = (smoothed > 0).fillna(False)

    signal = (trend_ok & curve_ok).astype(int)
    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Yield Curve Position Sizing (NY Fed recession probability)
# ---------------------------------------------------------------------------

def yield_curve_sizing(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Scale TQQQ position based on yield spread level.
    Full position when steep, reduced when flat, zero when inverted.
    Uses fractional signals: 1.0, 0.75, 0.5, 0.25, 0."""
    spread = data["YIELD_SPREAD"]["Close"]
    smoothed = spread.rolling(10).mean()

    signal = pd.Series(0.0, index=spread.index)
    for i in range(len(smoothed)):
        s = smoothed.iloc[i]
        if pd.isna(s):
            signal.iloc[i] = 1.0
        elif s > 1.5:
            signal.iloc[i] = 1.0
        elif s > 0.5:
            signal.iloc[i] = 0.75
        elif s > 0:
            signal.iloc[i] = 0.5
        elif s > -0.5:
            signal.iloc[i] = 0.25
        else:
            signal.iloc[i] = 0.0

    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Yield Curve + VIX + SMA Composite
# ---------------------------------------------------------------------------

def yield_vix_sma_composite(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Three-signal composite:
    - Yield curve spread > 0 (no inversion)
    - QQQ > 200-day SMA (uptrend)
    - VIX < 30 (no panic)
    Score 0-3: full position at 3, half at 2, out at 0-1."""
    spread = data["YIELD_SPREAD"]["Close"].rolling(10).mean()
    qqq_close = data["QQQ"]["Close"]
    ma200 = sma(qqq_close, 200)
    vix_close = data["VIX"]["Close"]

    curve_ok = (spread > 0).reindex(qqq_close.index, method="ffill").fillna(True).astype(int)
    trend_ok = (qqq_close > ma200).astype(int)
    vol_ok = (vix_close < 30).reindex(qqq_close.index, method="ffill").fillna(True).astype(int)

    score = curve_ok + trend_ok + vol_ok

    signal = pd.Series(0.0, index=qqq_close.index)
    signal[score == 3] = 1.0
    signal[score == 2] = 0.5
    signal[score <= 1] = 0.0

    signal = signal.reindex(data["TQQQ"].index, method="ffill").fillna(0)
    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: QQQ Buy and Hold (unleveraged baseline)
# ---------------------------------------------------------------------------

def qqq_buy_and_hold(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Always in QQQ (unleveraged). Uses 'QQQ' key for evaluation."""
    close = data["QQQ"]["Close"]
    return pd.Series(1, index=close.index, name="signal")


# ===========================================================================
# FRACTIONAL / SCALING STRATEGIES
# ===========================================================================

# ---------------------------------------------------------------------------
# Strategy: Graduated SMA200 (scale by distance from MA)
# ---------------------------------------------------------------------------

def graduated_sma200(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Scale position based on how far above/below the 200-day SMA.
    Far above = full position, near MA = partial, below = out.

    Position sizing:
      > 5% above SMA: 100%
      > 2% above SMA: 75%
      > 0% (at/above SMA): 50%
      Below SMA: 0%
    """
    qqq_close = data["QQQ"]["Close"]
    ma200 = sma(qqq_close, 200)
    pct_above = (qqq_close - ma200) / ma200

    signal = pd.Series(0.0, index=qqq_close.index)
    signal[pct_above > 0.05] = 1.0
    signal[(pct_above > 0.02) & (pct_above <= 0.05)] = 0.75
    signal[(pct_above > 0.0) & (pct_above <= 0.02)] = 0.50
    signal[pct_above <= 0.0] = 0.0

    signal = signal.reindex(data["TQQQ"].index, method="ffill").fillna(0)
    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Half-Kelly SMA200 (Kelly criterion position sizing)
# ---------------------------------------------------------------------------

def half_kelly_sma200(data: dict[str, pd.DataFrame]) -> pd.Series:
    """SMA200 trend filter + Half-Kelly position sizing.

    Only invest when above 200-day SMA. Size the position using
    half the Kelly fraction based on rolling 63-day (quarterly) Sharpe.

    Kelly fraction = mean_return / variance
    Half-Kelly = 0.5 * Kelly, clamped to [0, 1]
    """
    qqq_close = data["QQQ"]["Close"]
    tqqq_close = data["TQQQ"]["Close"]
    ma200 = sma(qqq_close, 200)
    uptrend = (qqq_close > ma200).reindex(tqqq_close.index, method="ffill").fillna(False)

    # Rolling stats on TQQQ returns
    tqqq_ret = tqqq_close.pct_change()
    rolling_mean = tqqq_ret.rolling(63).mean()
    rolling_var = tqqq_ret.rolling(63).var()

    # Kelly fraction: mean / variance, then half it
    kelly = rolling_mean / rolling_var.replace(0, np.nan)
    half_kelly = (kelly * 0.5).clip(0, 1).fillna(0)

    signal = pd.Series(0.0, index=tqqq_close.index)
    signal[uptrend] = half_kelly[uptrend]

    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Scale-in SMA200 (pilot position + confirmation adds)
# ---------------------------------------------------------------------------

def scale_in_sma200(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Pilot position at SMA200 cross, add on confirmation.

    When QQQ crosses above 200-day SMA:
      Day 0: 33% position (pilot)
      +10 days still above: add to 66%
      +20 days still above: full 100%
    When QQQ crosses below 200-day SMA: exit fully.
    """
    qqq_close = data["QQQ"]["Close"]
    ma200 = sma(qqq_close, 200)
    above = (qqq_close > ma200)

    signal = pd.Series(0.0, index=qqq_close.index)
    days_above = 0

    for i in range(len(qqq_close)):
        if pd.isna(ma200.iloc[i]):
            signal.iloc[i] = 0
            continue

        if above.iloc[i]:
            days_above += 1
            if days_above >= 20:
                signal.iloc[i] = 1.0
            elif days_above >= 10:
                signal.iloc[i] = 0.66
            else:
                signal.iloc[i] = 0.33
        else:
            days_above = 0
            signal.iloc[i] = 0.0

    signal = signal.reindex(data["TQQQ"].index, method="ffill").fillna(0)
    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Scale-out with trailing (lock in profits progressively)
# ---------------------------------------------------------------------------

def scale_out_trailing(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Full in when SMA200 says buy. Scale out as gains accumulate.

    Start at 100% when entering. As position gains:
      +20% from entry: sell down to 75% (lock 25% profit)
      +50% from entry: sell down to 50%
      +100% from entry: sell down to 33% (let rest run)
    Reset to 100% on new entry after being fully out.
    Below SMA200: fully out.
    """
    qqq_close = data["QQQ"]["Close"]
    tqqq_close = data["TQQQ"]["Close"]
    ma200 = sma(qqq_close, 200)
    uptrend = (qqq_close > ma200).reindex(tqqq_close.index, method="ffill").fillna(False)

    signal = pd.Series(0.0, index=tqqq_close.index)
    entry_price = 0.0
    in_trade = False

    for i in range(len(tqqq_close)):
        if not uptrend.iloc[i]:
            in_trade = False
            signal.iloc[i] = 0.0
            continue

        price = tqqq_close.iloc[i]

        if not in_trade:
            in_trade = True
            entry_price = price
            signal.iloc[i] = 1.0
        else:
            gain = (price - entry_price) / entry_price if entry_price > 0 else 0
            if gain >= 1.0:
                signal.iloc[i] = 0.33
            elif gain >= 0.5:
                signal.iloc[i] = 0.50
            elif gain >= 0.2:
                signal.iloc[i] = 0.75
            else:
                signal.iloc[i] = 1.0

    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Strategy: Graduated SMA200 + Yield Curve overlay
# ---------------------------------------------------------------------------

def graduated_sma_yield(data: dict[str, pd.DataFrame]) -> pd.Series:
    """Graduated SMA200 position sizing with yield curve safety override.

    Uses graduated_sma200 for base sizing, but reduces by 50%
    if yield curve has been inverted for 63+ days (recession risk).
    """
    base = graduated_sma200(data)
    spread = data["YIELD_SPREAD"]["Close"]
    smoothed = spread.rolling(10).mean()

    # Track if inverted for 63+ days
    inverted_days = 0
    recession_risk = pd.Series(False, index=spread.index)
    for i in range(len(smoothed)):
        if pd.isna(smoothed.iloc[i]):
            continue
        if smoothed.iloc[i] < 0:
            inverted_days += 1
            if inverted_days >= 63:
                recession_risk.iloc[i] = True
        else:
            inverted_days = 0

    recession_risk = recession_risk.reindex(base.index, method="ffill").fillna(False)
    signal = base.copy()
    signal[recession_risk] = signal[recession_risk] * 0.5

    signal.name = "signal"
    return signal


# ---------------------------------------------------------------------------
# Registry of all strategies
# ---------------------------------------------------------------------------

# Base names use {idx} for the base index and {lev} for the leveraged product
_STRATEGY_TEMPLATES = {
    "Buy & Hold (baseline)":         buy_and_hold,
    "{idx} 200-day SMA":             qqq_sma200,
    "{idx} Golden Cross (50/200)":   qqq_golden_cross,
    "{idx} Weekly MACD":             qqq_weekly_macd,
    "{lev} RSI(14) 30/70":           tqqq_rsi,
    "RSI + Trend Filter":            rsi_with_trend,
    "VIX vs Realized Vol":           vix_filter,
    "Drawdown Buyer (50%)":          drawdown_buyer,
    "Trailing Stop 15%":             trailing_stop,
    "Composite (SMA+MACD+RSI)":      composite,
    "Yield Curve Inversion":         yield_curve_inversion,
    "Yield Curve Un-Inversion":      yield_curve_uninversion,
    "Yield Curve + SMA200":          yield_curve_sma,
    "Yield Curve Sizing":            yield_curve_sizing,
    "Yield+VIX+SMA Composite":       yield_vix_sma_composite,
    "Graduated SMA200":              graduated_sma200,
    "Half-Kelly SMA200":             half_kelly_sma200,
    "Scale-In SMA200":               scale_in_sma200,
    "Scale-Out Trailing":            scale_out_trailing,
    "Graduated SMA + Yield":         graduated_sma_yield,
}

_QQQ_STRATEGY_TEMPLATES = {
    "{idx} Buy & Hold (no leverage)": qqq_buy_and_hold,
}


def get_strategies(idx_name: str = "QQQ", lev_name: str = "TQQQ") -> dict:
    """Return strategy registry with names adapted to the index being tested."""
    return {
        k.format(idx=idx_name, lev=lev_name): v
        for k, v in _STRATEGY_TEMPLATES.items()
    }


def get_unleveraged_strategies(idx_name: str = "QQQ") -> dict:
    """Return unleveraged strategy registry with names adapted to the index."""
    return {
        k.format(idx=idx_name, lev=idx_name): v
        for k, v in _QQQ_STRATEGY_TEMPLATES.items()
    }


# Default registries (backward compatible — used by existing scripts)
STRATEGIES = get_strategies("QQQ", "TQQQ")
QQQ_STRATEGIES = get_unleveraged_strategies("QQQ")
