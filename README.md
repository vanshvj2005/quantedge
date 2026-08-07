# QuantEdge

**Nifty 500 ML ranking & backtest platform, built from scratch in Python with production discipline.**

QuantEdge ranks the full Nifty 500 universe by predicted 10-day return probability using leak-proof ML, evaluates the strategy against the benchmark with a realistic backtest, and surfaces the results through an interactive Streamlit dashboard. Built across 10 disciplined phases with review gates and 29 pytest tests — including positive controls that verify the leakage audits themselves can fail, not just pass.

---

## Headline finding — the honest version

| Metric | Strategy | Nifty 500 benchmark |
|---|---|---|
| Total return (2024 → 2026 YTD) | **71.0%** | 20.4% |
| Precision @ top-decile | 52–54% (flat across years) | — |
| 2025 AUC | **0.492** | — (below random) |

**The 71% headline is regime-dependent, not evidence of model skill.**

The strategy beat the benchmark in 2024 and 2026 YTD. In 2025, the classifier's AUC was 0.492 — worse than random — yet the portfolio still didn't dramatically underperform because concentrated bullish positioning during a strong-beta window absorbed the weak signal. Decomposition of yearly performance revealed this clearly.

I chose to document this openly as the primary finding rather than lead with the flashy return. See [`docs/METHODOLOGY.md`](./docs/METHODOLOGY.md) for the per-year decomposition and the honest verdict.

---

## What's inside

- **8-layer modular Python backend** — data pipeline → features → labeling → models → ranking → backtest → live data → dashboard. Every layer is independently testable, with zero cross-imports between features and labels (structural leak-proofing).
- **Full Nifty 500 coverage** — 500 stocks × 10 years of daily OHLCV, ~1 million rows, stored as columnar Parquet for fast reads.
- **Leak-proof ML pipeline** — 24 technical features engineered with runtime lookahead audits. Strict time-based splits (train ≤ 2022, val = 2023, test ≥ 2024). Sealed test set evaluated exactly once, no post-hoc tuning.
- **Two models compared** — HistGradientBoosting (sklearn) and XGBoost, with early stopping on validation loss. Both use the same feature matrix and labels.
- **Realistic backtest** — 3 portfolio construction variants (staggered daily tranches, single-batch periodic, 20-day horizon) with transaction cost modeling and Nifty 500 benchmark comparison.
- **Zerodha Kite Connect integration** — OAuth 2.0 flow with fail-fast `PermissionException` handling, 60-second retry cache, and graceful degradation to yfinance when free-tier endpoints are denied.
- **Streamlit dashboard** — 5 sections covering pipeline status, backtest performance, ranking output, per-year regime breakdown, and prominent limitations. Interactive Plotly candlestick charts.
- **29 pytest tests with positive controls** — every leakage audit has a test that verifies the audit CAN fail on synthetic bad data, not just pass on real data.

---

## Tech stack

**Core**: Python 3.12, pandas, numpy, pyarrow (Parquet)
**ML**: scikit-learn, XGBoost, HistGradientBoosting
**Live data**: kiteconnect (Zerodha), yfinance (fallback)
**Dashboard**: Streamlit, Plotly
**Testing**: pytest with positive controls
**Concurrency**: ThreadPoolExecutor with exponential-backoff retry

Built with **Claude Code** as an AI pair-programmer across 10 disciplined phases with justification-and-evidence review gates between each. Every design decision was reviewed and gated; the AI accelerated implementation but did not own architecture or catch its own bugs.

---

## Repo structure

```
quantedge/
├── src/                 # 8-layer modular backend
│   ├── data/            # Nifty 500 ingestion, Parquet storage
│   ├── features/        # 24 leak-proof technical features
│   ├── labels/          # Forward-return labeling (structurally isolated)
│   ├── models/          # HistGradientBoosting + XGBoost training
│   ├── ranking/         # Daily cross-sectional ranking
│   ├── backtest/        # 3-variant portfolio simulation
│   ├── live/            # Kite Connect + yfinance fallback
│   └── dashboard/       # Streamlit UI components
├── tests/               # 29 pytest tests, including positive controls
├── data/                # Raw + processed Parquet files
├── models/              # Trained model artifacts (.joblib)
├── docs/                # METHODOLOGY.md, KITE_SETUP.md
├── scripts/             # Utility CLIs (data refresh, retrain)
├── .streamlit/          # Dashboard config
├── app.py               # Streamlit entry point
├── requirements.txt     # Pinned dependencies
└── pytest.ini           # Test configuration
```

---

## Local setup

Requires Python 3.12.

```bash
git clone https://github.com/vanshvj2005/quantedge.git
cd quantedge

# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# (Optional) Copy env template if you want Kite Connect live data
cp .env.example .env
# Fill in KITE_API_KEY and KITE_API_SECRET — see docs/KITE_SETUP.md

# Run the dashboard
streamlit run app.py
```

The dashboard runs locally on `http://localhost:8501`. If you don't configure Kite credentials, the app gracefully falls back to yfinance for live-price display.

---

## Running the pipeline end-to-end

```bash
# 1. Refresh Nifty 500 daily OHLCV (idempotent, uses cached data where fresh)
python -m src.data.refresh

# 2. Engineer features + labels (leak-proof, order-enforced)
python -m src.features.build
python -m src.labels.build

# 3. Train + evaluate both models on the sealed test set
python -m src.models.train

# 4. Generate today's ranking
python -m src.ranking.rank

# 5. Run the backtest
python -m src.backtest.run

# 6. Launch the dashboard
streamlit run app.py
```

Or run everything at once:

```bash
python -m scripts.full_pipeline
```

---

## Running the tests

```bash
pytest                    # runs all 29 tests
pytest -v                 # verbose output
pytest tests/test_leakage.py -v   # just the leakage audits
```

All tests pass on Python 3.12. CI configuration is in progress (Phase 10).

---

## What I'd do next

Honest list of things that are NOT shipped and would meaningfully improve the system:

- **Fundamental features** — earnings surprises, valuation z-scores, sector-relative signals. Current model is purely technical.
- **Explicit regime detection** — the strategy shouldn't deploy capital in market conditions where the model has no demonstrated edge.
- **Live paper-trading loop** — currently the Kite integration is authenticated and validated, but the daily order-placement loop is not live.
- **Model interpretability** — SHAP or permutation importance to understand which features drive predictions.
- **Broader universe** — extend beyond Nifty 500 to include mid-caps and small-caps for coverage.

---

## Documentation

- [`docs/METHODOLOGY.md`](./docs/METHODOLOGY.md) — full technical methodology, leakage audits, and per-year performance decomposition
- [`docs/KITE_SETUP.md`](./docs/KITE_SETUP.md) — Zerodha Kite Connect setup and OAuth flow

---

## Author

**Vansh Jain**
Final-year B.Tech CSE (AI/ML) at VIT Bhopal · Graduating 2027
[LinkedIn](https://www.linkedin.com/in/vansh-jain-a4b86b287/) · [GitHub](https://github.com/vanshvj2005)

---

## License

MIT — see [`LICENSE`](./LICENSE).

---

## Why this exists

Most retail ML stock projects either overhype their accuracy (usually because of data leakage) or lack production discipline. I built QuantEdge to see if I could ship one that took both the ML rigor and the engineering seriously — and to be honest with myself about what the results actually meant.

The 71% return isn't the story. **The regime decomposition is.**
