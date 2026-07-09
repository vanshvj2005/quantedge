"""Backtest Performance section: interactive equity curve (Plotly, replacing
Phase 6's static PNG), headline metrics vs. Nifty 500 buy-and-hold, a
per-year regime breakdown (portfolio/benchmark/alpha alongside
classification precision/AUC), and an honest verdict.

Recomputes the backtest fresh (cached) rather than depending on Phase 6's
saved data/backtest_results/*.parquet files, which are gitignored and won't
exist on a fresh clone — consistent with performance.py's approach.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_auc_score

from src.backtest import reporter, simulator
from src.dashboard.shared_cache import get_joined_universe_split
from src.models import dataset, evaluate, train

HOLD_DAYS = 10
MODEL_NAME = "histgb"

COLOR_STRATEGY = "#10B981"
COLOR_BENCHMARK = "#94A3B8"


@st.cache_data(ttl=3600)
def _run_primary_backtest():
    model = train.load_latest_model(MODEL_NAME)
    close_pivot = simulator.load_close_pivot()

    # Reuses the same cached split as performance.py instead of calling
    # simulator.load_predictions() (which would rebuild the full joined
    # universe again) -- see shared_cache.py for why this matters on
    # Streamlit Cloud's free-tier RAM limit.
    _, _, test_df = get_joined_universe_split()
    proba = model.predict_proba(test_df[dataset.FEATURE_COLS])[:, 1]
    predictions = test_df[["ticker", dataset.TARGET_COL]].copy()
    predictions["predicted_proba"] = proba

    trading_calendar = close_pivot.index[close_pivot.index >= dataset.TEST_START]

    equity, trades = simulator.simulate_staggered_tranches(
        predictions, close_pivot, trading_calendar, hold_days=HOLD_DAYS
    )
    benchmark_equity = simulator.load_benchmark_equity(trading_calendar)
    return equity, trades, benchmark_equity, predictions


def _yearly_breakdown(equity, benchmark_equity, trades, predictions) -> pd.DataFrame:
    trade_years = pd.to_datetime(trades["entry_date"]).dt.year
    rows = []
    for year, grp in equity.groupby(equity.index.year):
        bench_grp = benchmark_equity.loc[grp.index]
        port_ret = grp["equity"].iloc[-1] / grp["equity"].iloc[0] - 1
        bench_ret = bench_grp["equity"].iloc[-1] / bench_grp["equity"].iloc[0] - 1

        pred_grp = predictions[predictions.index.year == year]
        precision, _ = evaluate.precision_at_top_decile(
            pred_grp["target_class"], pred_grp["predicted_proba"].to_numpy()
        )
        auc = roc_auc_score(pred_grp["target_class"], pred_grp["predicted_proba"])

        rows.append({
            "Year": year,
            "Portfolio Return": port_ret,
            "Benchmark Return": bench_ret,
            "Alpha": port_ret - bench_ret,
            "Trades": int((trade_years == year).sum()),
            "Precision@Top-Decile": precision,
            "AUC-ROC": auc,
        })
    return pd.DataFrame(rows)


def _format_yearly(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("Portfolio Return", "Benchmark Return", "Alpha"):
        out[col] = out[col].map(lambda v: f"{v:+.1%}")
    out["Precision@Top-Decile"] = out["Precision@Top-Decile"].map(lambda v: f"{v:.1%}")
    out["AUC-ROC"] = out["AUC-ROC"].map(lambda v: f"{v:.3f}")
    return out


def render() -> None:
    st.subheader("Backtest Performance — Option A (Staggered Tranches), 10-Day Hold")
    st.caption(
        "Buy top-10 ranked stocks daily, staggered across 10 capital tranches, "
        "hold 10 trading days, 0.1% round-trip cost. 2024-01-01 onwards, "
        "evaluated on the sealed test set."
    )

    with st.spinner("Running backtest simulation..."):
        equity, trades, benchmark_equity, predictions = _run_primary_backtest()

    strategy_metrics = reporter.compute_all_metrics(equity["equity"], trades)
    benchmark_metrics = reporter.compute_all_metrics(benchmark_equity["equity"], trades.iloc[0:0])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity.index, y=equity["equity"], name="Strategy",
        line=dict(color=COLOR_STRATEGY, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=benchmark_equity.index, y=benchmark_equity["equity"], name="Nifty 500 buy-and-hold",
        line=dict(color=COLOR_BENCHMARK, width=2, dash="dash"),
    ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=420,
        margin=dict(l=20, r=20, t=20, b=20),
        yaxis_title="Equity (normalized, start = 1.0)",
        legend=dict(orientation="h", y=1.06, x=1, xanchor="right"),
    )
    st.plotly_chart(fig, width="stretch")

    metrics_table = pd.DataFrame([
        {
            "Series": "Strategy",
            "Total Return": f"{strategy_metrics['total_return']:+.1%}",
            "Annualized": f"{strategy_metrics['annualized_return']:+.1%}",
            "Sharpe": f"{strategy_metrics['sharpe_ratio']:.2f}",
            "Max Drawdown": f"{strategy_metrics['max_drawdown']:.1%}",
            "Hit Rate": f"{strategy_metrics['hit_rate']:.1%}",
            "Trades": strategy_metrics["n_trades"],
        },
        {
            "Series": "Nifty 500 buy-and-hold",
            "Total Return": f"{benchmark_metrics['total_return']:+.1%}",
            "Annualized": f"{benchmark_metrics['annualized_return']:+.1%}",
            "Sharpe": f"{benchmark_metrics['sharpe_ratio']:.2f}",
            "Max Drawdown": f"{benchmark_metrics['max_drawdown']:.1%}",
            "Hit Rate": "—",
            "Trades": 0,
        },
    ])
    st.dataframe(metrics_table, width="stretch", hide_index=True)

    st.markdown("#### Per-year regime breakdown")
    st.caption(
        "Answers whether the strategy's edge tracks classification precision (a real "
        "signal-strength story) or diverges from it (a portfolio-construction/regime "
        "story) — see the honest verdict below."
    )
    yearly = _yearly_breakdown(equity, benchmark_equity, trades, predictions)
    st.dataframe(_format_yearly(yearly), width="stretch", hide_index=True)

    st.markdown("#### Honest verdict")
    st.info(
        "The strategy beats Nifty 500 buy-and-hold over the full 2024-2026 test "
        "window, but the outperformance is concentrated in the 2024 bull run and is "
        "predominantly a **portfolio-construction/regime effect amplifying a "
        "consistently weak classification signal** (52-54% precision@top-decile, "
        "AUC ~0.51 in most years) — not evidence the model got better at picking "
        "stocks that year. One year (2025) even showed AUC below 0.5, meaning no "
        "real ranking signal at all, yet the portfolio still roughly tracked the "
        "benchmark — consistent with returns coming from general market exposure, "
        "not stock-picking skill. **This strategy has no demonstrated edge in "
        "choppier market conditions** — that's the honest caveat, not a footnote."
    )
