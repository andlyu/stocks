#!/usr/bin/env python3
"""Analyze VIX vs Realized Vol strategy trade frequency in detail."""

import numpy as np
from data import fetch_all
from strategies import vix_filter

data = fetch_all()
signal = vix_filter(data)

# Find trade entries and exits
transitions = signal.diff().fillna(0)
buys = transitions[transitions == 1]
sells = transitions[transitions == -1]

print(f"Total trading days: {len(signal)}")
print(f"Days IN market: {signal.sum()} ({signal.mean():.1%})")
print(f"Days OUT: {(signal == 0).sum()} ({(signal == 0).mean():.1%})")
print(f"\nBuy signals: {len(buys)}")
print(f"Sell signals: {len(sells)}")

# Hold durations
in_periods = []
out_periods = []
current_state = signal.iloc[0]
current_start = signal.index[0]

for i in range(1, len(signal)):
    if signal.iloc[i] != current_state:
        duration = (signal.index[i] - current_start).days
        if current_state == 1:
            in_periods.append(duration)
        else:
            out_periods.append(duration)
        current_state = signal.iloc[i]
        current_start = signal.index[i]

in_periods = np.array(in_periods)
out_periods = np.array(out_periods)

print(f"\n--- Hold Periods (days IN market) ---")
print(f"  Count: {len(in_periods)}")
print(f"  Mean:  {in_periods.mean():.1f} days")
print(f"  Median: {np.median(in_periods):.0f} days")
print(f"  Min:   {in_periods.min()} days")
print(f"  Max:   {in_periods.max()} days")
print(f"  <5 days:   {(in_periods < 5).sum()} ({(in_periods < 5).mean():.0%})")
print(f"  5-20 days: {((in_periods >= 5) & (in_periods <= 20)).sum()} ({((in_periods >= 5) & (in_periods <= 20)).mean():.0%})")
print(f"  >20 days:  {(in_periods > 20).sum()} ({(in_periods > 20).mean():.0%})")

print(f"\n--- Out Periods (days OUT of market) ---")
print(f"  Count: {len(out_periods)}")
print(f"  Mean:  {out_periods.mean():.1f} days")
print(f"  Median: {np.median(out_periods):.0f} days")

# Trades per year
years = (signal.index[-1] - signal.index[0]).days / 365.25
print(f"\n--- Frequency ---")
print(f"  Period: {years:.1f} years")
print(f"  Trades/year: {len(buys) / years:.1f} buys, {len(sells) / years:.1f} sells")
print(f"  Avg round-trips/year: {len(buys) / years:.1f}")
print(f"  Avg gap between trades: {365.25 / (len(buys) / years):.0f} days")
