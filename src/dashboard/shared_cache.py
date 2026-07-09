"""Shared, deduplicated caches used across multiple dashboard sections.

Streamlit caches by function identity: if performance.py and backtest.py
each independently called dataset.load_joined_universe() inside their own
private @st.cache_data functions, they'd each build and (transiently) hold
their own ~500-900MB copy of the same concatenated frame. Centralizing the
load here means both sections share one cache entry -- meaningfully lower
peak memory on Streamlit Cloud's free tier (~1GB RAM), and the second
section's page load is instant instead of rebuilding from scratch.
"""

import streamlit as st

from src.models import dataset


@st.cache_data(ttl=3600)
def get_joined_universe_split():
    df = dataset.load_joined_universe()
    return dataset.split_by_date(df)
