"""Limitations & Disclaimers section. Rendered with prominent placement in
app.py (near the top, not buried at the bottom) per explicit instruction --
a reader should see this before the Top 10 table, not after scrolling past
everything else.
"""

import streamlit as st


def render_banner() -> None:
    """Compact, always-visible disclaimer — shown near the top of the page."""
    st.warning(
        "**This is a research portfolio project, not investment advice.** "
        "Realistic ML accuracy on stock direction is 52-55% — high-accuracy claims "
        "usually indicate data leakage. Past backtest performance does not predict "
        "future returns.",
        icon="⚠️",
    )


def render_full() -> None:
    st.subheader("Limitations & Disclaimers")

    st.error(
        "**This is a research portfolio project, not investment advice.** "
        "Nothing here is a recommendation to buy or sell any security."
    )

    st.markdown("""
#### On the model's accuracy
**Realistic ML accuracy on stock direction is 52-55%.** This model's test-set
precision@top-decile and accuracy land in exactly that range — that's the
honest, expected result for this kind of problem, not a shortcoming to
apologize for. **High-accuracy claims (>65% precision@top-decile, >80%
accuracy) on a task this hard usually indicate data leakage**, not skill —
treat any dashboard or report claiming otherwise with suspicion, including
this one if the numbers ever look "too good."

#### On the backtest
**Past backtest performance does not predict future returns.** The Backtest
Performance section shows this explicitly: this strategy's apparent edge
was concentrated in the 2024 bull run and is largely a portfolio-
construction effect amplifying a persistently weak signal — not proof the
model reliably picks winners. One test year (2025) showed a ranking signal
statistically indistinguishable from random (AUC below 0.5).

#### Known limitations
- **Single 10-day horizon, one model family.** Only HistGradientBoosting on
  a 10-day forward return is the production model; XGBoost and a 20-day
  horizon were built as robustness checks, not deployed alternatives.
- **~2.5 years of sealed test data** (2024-2026) is a small out-of-sample
  window with wide statistical uncertainty — one bad or good year can swing
  the headline numbers substantially, as the per-year breakdown shows.
- **One market regime.** All test data comes from a single multi-year
  stretch of Indian market conditions; the model has not been evaluated
  through a full bear market or high-volatility crisis period.
- **No fundamentals or news sentiment** are used as model inputs — not a
  bug, a deliberate leak-proofing decision (current-snapshot fundamentals
  and live-only news would leak future/current information into historical
  training rows). This means the model is blind to company-specific events
  (earnings surprises, corporate actions, regulatory news) that a human or a
  fundamentals-aware system would catch.
- **Live price data depends on your Kite Connect plan.** The free Personal
  tier does not include live market data — the dashboard falls back to
  cached last-close prices in that case, clearly labeled.
- **Backtest costs are simplified.** A flat 0.1% round-trip transaction cost
  is modeled; real-world slippage, market impact at scale, and taxes are
  not.
""")
