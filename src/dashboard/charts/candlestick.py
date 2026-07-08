"""Reusable Plotly candlestick + volume + SMA20/50 chart component.

Layout pattern (2-row subplot, price on top / volume below) is adapted from
v1's price_chart() in stock-analyzer/app.py, per the v1 UI audit -- the
trade-entry-marker overlay and v1's specific `trades` list coupling are
deliberately dropped, since this component only ever needs a plain OHLCV
frame, nothing from v1's backtest data structures.

SMA20/50 here are raw price-level moving averages for the chart's y-axis,
computed fresh from Close -- distinct from the model's dist_sma20/dist_sma50
features (Phase 2), which are normalized and never meant for direct
plotting alongside price.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

DEFAULT_LOOKBACK_DAYS = 60
SMA_SHORT_WINDOW = 20
SMA_LONG_WINDOW = 50

# Matches .streamlit/config.toml's palette
COLOR_SMA_SHORT = "#38BDF8"  # sky blue
COLOR_SMA_LONG = "#F59E0B"  # amber
COLOR_VOLUME = "#374151"  # slate gray


def candlestick_chart(df: pd.DataFrame, ticker: str, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> go.Figure:
    """df must have Open/High/Low/Close/Volume columns, DatetimeIndex.
    SMA20/50 are computed on the full history first (so the SMA is correct
    at the start of the displayed window), then the whole frame is
    truncated to the last `lookback_days` rows for display.
    """
    sma_short = df["Close"].rolling(SMA_SHORT_WINDOW).mean()
    sma_long = df["Close"].rolling(SMA_LONG_WINDOW).mean()

    window = df.tail(lookback_days)
    sma_short = sma_short.tail(lookback_days)
    sma_long = sma_long.tail(lookback_days)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=[0.75, 0.25],
        subplot_titles=(f"{ticker} — Price with SMA20/50", "Volume"),
    )

    fig.add_trace(go.Candlestick(
        x=window.index, open=window["Open"], high=window["High"],
        low=window["Low"], close=window["Close"], name="OHLC",
        showlegend=False,
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=window.index, y=sma_short, name=f"SMA{SMA_SHORT_WINDOW}",
        line=dict(color=COLOR_SMA_SHORT, width=1.2),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=window.index, y=sma_long, name=f"SMA{SMA_LONG_WINDOW}",
        line=dict(color=COLOR_SMA_LONG, width=1.2),
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=window.index, y=window["Volume"], name="Volume",
        marker_color=COLOR_VOLUME, showlegend=False,
    ), row=2, col=1)

    fig.update_layout(
        height=500, xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", y=1.06, x=1, xanchor="right"),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
