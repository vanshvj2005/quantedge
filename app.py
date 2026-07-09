"""QuantEdge v2 — Streamlit dashboard main entrypoint.

Run:
    streamlit run app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from src.dashboard.sections import backtest, limitations, methodology, performance, today
from src.models import train
from src.ranking import daily_ranker as ranker

st.set_page_config(page_title="QuantEdge — AI-Ranked Nifty 500", page_icon="📈", layout="wide")

PRIMARY_MODEL = "histgb"
TOP_N = 10

# TODO: once this repo is pushed to GitHub, replace with the real URL.
# Deliberately left out rather than a fake placeholder link (v1's orphaned
# index.html shipped with unfilled "YOUR_GITHUB" links -- not repeating that).
GITHUB_URL = None


@st.cache_data(ttl=3600)
def _get_rankings(model_name: str, top_n: int):
    model = train.load_latest_model(model_name)
    as_of_date = ranker.latest_available_date()
    ranked = ranker.rank_stocks(as_of_date, model, top_n=top_n)
    return ranked, as_of_date


def render_header() -> None:
    st.title("📈 QuantEdge")
    tagline = (
        "An honest, leak-proof ML system for ranking Nifty 500 stocks by predicted "
        "10-day up-move probability — built to show real, modest results, not "
        "inflated ones."
    )
    if GITHUB_URL:
        tagline += f" [GitHub]({GITHUB_URL})"
    st.caption(tagline)
    limitations.render_banner()


def main() -> None:
    render_header()

    tab_today, tab_performance, tab_backtest, tab_methodology, tab_limitations = st.tabs(
        ["Today's Top 10", "Model Performance", "Backtest Performance", "Methodology", "Limitations"]
    )

    with tab_today:
        with st.spinner("Ranking today's universe..."):
            ranked, as_of_date = _get_rankings(PRIMARY_MODEL, TOP_N)
        st.caption(f"Ranked as of {as_of_date.date()} using the locked {PRIMARY_MODEL} model.")
        today.render(ranked)

    with tab_performance:
        performance.render(PRIMARY_MODEL)

    with tab_backtest:
        backtest.render()

    with tab_methodology:
        methodology.render()

    with tab_limitations:
        limitations.render_full()


if __name__ == "__main__":
    main()
