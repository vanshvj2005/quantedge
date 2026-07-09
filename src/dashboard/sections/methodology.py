"""Methodology section: plain-language explanation of how QuantEdge v2
works, for a reader who wants to understand the system, not just trust it.
"""

import streamlit as st


def render() -> None:
    st.subheader("Methodology")

    st.markdown("""
QuantEdge v2 ranks the Nifty 500 universe daily by a machine-learned
probability that each stock rises **10 trading days** from now, then
backtests a systematic strategy built on that ranking. Every step below is
designed so the model can never see the future during training or tuning.

#### Data sources
- **Daily OHLCV** for all 500 Nifty 500 constituents, 10 years of history,
  via `yfinance`.
- **Nifty 500 index** (`^CRSLDX`) as the buy-and-hold benchmark.
- **Live prices** (optional): Zerodha Kite Connect, when configured — falls
  back to cached last-close prices otherwise (see Limitations).
- Fundamentals and news sentiment are **deliberately excluded** from
  training — see below.

#### Feature engineering
24 features per stock per day: multi-horizon returns, momentum, moving-
average distance (normalized by price — not raw levels, since the model
trains across differently-priced stocks at once), RSI, MACD, Bollinger
%B, realized volatility, volume, and 52-week price position. Every feature
is verified backward-looking at runtime — not just by convention — via two
independent audits: truncating each ticker's history and recomputing (the
value at date *t* must be identical), and shuffling future rows and
recomputing (the value at date *t* must be unchanged either way).

#### Target
Binary: does `Close[t+10] > Close[t]`? No magnitude threshold, no
fundamentals/sentiment as inputs — those introduce look-ahead risk (see
Limitations).

#### Train / validation / test split
Strictly chronological, no shuffling, no walk-forward, no k-fold:
- **Train**: everything available up to 2022-12-31
- **Validation**: 2023 — all tuning and early-stopping happens here
- **Test**: 2024-01-01 onwards — **sealed**, evaluated once, never used to
  pick a model or tune a hyperparameter

#### Ranking & backtest
The locked model (HistGradientBoostingClassifier) ranks all eligible
tickers by predicted probability each day. The backtest simulates buying
the top 10 daily, staggered across 10 capital tranches (so exactly one
tranche's positions mature and reopen each trading day), holding 10 days,
with a 0.1% round-trip transaction cost — compared against Nifty 500
buy-and-hold, on the same sealed 2024+ test window.
""")
