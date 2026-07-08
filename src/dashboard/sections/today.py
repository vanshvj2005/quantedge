"""Today's Top 10 section: rank the Nifty 500 universe by predicted
up-move probability, show current price (live via Kite if available, else
cached last close from the historical data), and an expandable candlestick
chart per stock.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_pipeline.nifty500_tickers import NIFTY500_NAMES
from src.dashboard.charts.candlestick import candlestick_chart
from src.live import kite_client, market_state

DATA_RAW_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data" / "raw"


@st.cache_data(ttl=300)
def _load_raw(ticker: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_RAW_DIR / f"{ticker}.parquet")


def _to_kite_instrument(ticker: str) -> str:
    return f"NSE:{ticker.removesuffix('.NS')}"


def render(ranked: pd.DataFrame) -> None:
    """ranked: the DataFrame from daily_ranker.rank_stocks() — columns
    rank, ticker, predicted_proba, current_price, plus key feature columns.
    """
    st.subheader("Today's Top 10 — Ranked by Predicted Up-Move Probability")

    tickers = ranked["ticker"].tolist()
    instruments = [_to_kite_instrument(t) for t in tickers]
    live_prices = kite_client.get_ltp(instruments)  # {} if unconfigured/denied — graceful by design

    table_rows = []
    for _, row in ranked.iterrows():
        ticker = row["ticker"]
        instrument = _to_kite_instrument(ticker)
        if instrument in live_prices:
            price, badge = live_prices[instrument], "🟢 Live"
        else:
            price, badge = row["current_price"], "⚪ Cached"

        table_rows.append({
            "Rank": int(row["rank"]),
            "Ticker": ticker,
            "Name": NIFTY500_NAMES.get(ticker, "—"),
            "Predicted Prob.": f"{row['predicted_proba']:.1%}",
            "Price (₹)": f"{price:,.2f}",
            "Source": badge,
        })

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    if not market_state.is_market_open():
        st.caption(
            "Market is currently closed (NSE hours: 9:15–15:30 IST, weekdays, "
            "excluding holidays) — prices shown are cached last-close values from "
            "the historical dataset, not necessarily today's close."
        )
    elif not live_prices:
        st.caption(
            "Kite live data unavailable (not configured, or your API plan doesn't "
            "include market data) — showing cached last-close prices. See "
            "docs/KITE_SETUP.md."
        )

    st.markdown("#### Chart detail")
    for _, row in ranked.iterrows():
        ticker = row["ticker"]
        name = NIFTY500_NAMES.get(ticker, "")
        with st.expander(f"#{int(row['rank'])} · {ticker} — {name}"):
            df = _load_raw(ticker)
            fig = candlestick_chart(df, ticker)
            st.plotly_chart(fig, use_container_width=True)
