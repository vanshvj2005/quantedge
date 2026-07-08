"""Walk-forward backtest: buy the top-N ranked stocks by predicted
up-move probability, hold for a fixed number of trading days, sell.

Two portfolio constructions:

- "staggered" (Option A, primary): a fresh batch of top-N picks opens every
  trading day, sized from a dedicated capital tranche. With a hold_days-day
  holding period, capital is split into hold_days equal tranches; in steady
  state exactly one tranche matures (sells) and reopens (buys) each day, so
  total capital deployed stays constant. This is the honest daily-rebalance
  test of the model's signal.
- "single_batch" (Option B, robustness check): one batch of top-N picks at a
  time, fully closed and reopened every hold_days trading days — no
  overlapping tranches. Isolates how much of Option A's result is
  transaction-cost drag from daily rebalancing vs. the underlying signal.

The model is applied, never retrained, during the walk — it was locked in
Phase 4. Predicted probabilities for the whole test window are computed
once up front (a single predict_proba call), not per day, since re-running
rank_stocks()'s file-reading path for every one of ~650 test days would mean
hundreds of thousands of Parquet reads.

Prices are forward-filled per ticker so a delisted/halted stock's exit uses
its last available price rather than crashing or being silently dropped.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.models import dataset

DATA_RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"

TRANSACTION_COST_ROUND_TRIP = 0.001  # 0.1%, deducted once at sell
TOP_N = 10


def load_close_pivot(tickers: list[str] | None = None) -> pd.DataFrame:
    """Wide Date x Ticker Close-price matrix, forward-filled per ticker so
    any (date, ticker) lookup on or after that ticker's first trade returns
    its last known price, never NaN."""
    if tickers is None:
        tickers = dataset.tickers_with_features()

    series = {}
    for ticker in tickers:
        raw = pd.read_parquet(DATA_RAW_DIR / f"{ticker}.parquet", columns=["Close"])
        series[ticker] = raw["Close"]

    pivot = pd.DataFrame(series).sort_index()
    pivot = pivot.ffill()
    return pivot


def load_predictions(model, labels_suffix: str = "_labels") -> pd.DataFrame:
    """Predicted probabilities for every (date, ticker) row in the test
    window, computed once. Columns: ticker, predicted_proba. Indexed by Date.
    """
    df = dataset.load_joined_universe(labels_suffix=labels_suffix)
    _, _, test_df = dataset.split_by_date(df)

    X_test = test_df[dataset.FEATURE_COLS]
    proba = model.predict_proba(X_test)[:, 1]

    predictions = test_df[["ticker", dataset.TARGET_COL]].copy()
    predictions["predicted_proba"] = proba
    return predictions


def _trading_days_after(trading_calendar: pd.DatetimeIndex, start_idx: int, n: int) -> pd.Timestamp | None:
    """The date n trading days after trading_calendar[start_idx], or None if
    it falls beyond the end of the calendar (backtest window ends first)."""
    target_idx = start_idx + n
    if target_idx >= len(trading_calendar):
        return None
    return trading_calendar[target_idx]


def _top_n_for_date(predictions: pd.DataFrame, date: pd.Timestamp, top_n: int) -> pd.DataFrame:
    todays = predictions.loc[predictions.index == date]
    return todays.sort_values("predicted_proba", ascending=False).head(top_n)


def _price(close_pivot: pd.DataFrame, date: pd.Timestamp, ticker: str) -> float:
    return float(close_pivot.loc[date, ticker])


def simulate_staggered_tranches(
    predictions: pd.DataFrame,
    close_pivot: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    hold_days: int,
    top_n: int = TOP_N,
    initial_capital: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Option A: staggered multi-tranche daily rebalance.

    Returns (equity_curve, trade_log). equity_curve is indexed by date with
    an 'equity' column. trade_log has one row per closed position.
    """
    n_tranches = hold_days
    tranche_capital = initial_capital / n_tranches

    open_tranches: dict[int, dict] = {}
    trade_log = []
    equity_rows = []

    for day_idx, date in enumerate(trading_calendar):
        maturing_ids = [tid for tid, t in open_tranches.items() if t["maturity_idx"] == day_idx]

        if day_idx < n_tranches:
            tranche_id = day_idx
            capital_available = tranche_capital
        else:
            assert len(maturing_ids) == 1, (
                f"Expected exactly one maturing tranche on day {day_idx}, got {maturing_ids}"
            )
            tranche_id = maturing_ids[0]
            matured = open_tranches.pop(tranche_id)
            capital_available = 0.0
            for ticker, pos in matured["positions"].items():
                exit_price = _price(close_pivot, date, ticker)
                gross_return = exit_price / pos["entry_price"] - 1
                net_return = gross_return - TRANSACTION_COST_ROUND_TRIP
                exit_value = pos["entry_value"] * (1 + net_return)
                capital_available += exit_value
                trade_log.append(
                    {
                        "tranche_id": tranche_id,
                        "ticker": ticker,
                        "entry_date": pos["entry_date"],
                        "exit_date": date,
                        "entry_price": pos["entry_price"],
                        "exit_price": exit_price,
                        "net_return": net_return,
                        "entry_value": pos["entry_value"],
                        "exit_value": exit_value,
                    }
                )

        todays_picks = _top_n_for_date(predictions, date, top_n)
        maturity_idx = day_idx + hold_days

        if len(todays_picks) == 0:
            # No valid ranking today -- hold this tranche's capital in cash
            # until the next trading day (shouldn't happen inside the real
            # test window, but a live system must not crash on it).
            open_tranches[tranche_id] = {
                "positions": {},
                "cash": capital_available,
                "maturity_idx": maturity_idx,
            }
        else:
            per_stock_capital = capital_available / len(todays_picks)
            positions = {}
            for ticker in todays_picks["ticker"]:
                entry_price = _price(close_pivot, date, ticker)
                positions[ticker] = {
                    "entry_price": entry_price,
                    "entry_date": date,
                    "entry_value": per_stock_capital,
                }
            open_tranches[tranche_id] = {
                "positions": positions,
                "cash": 0.0,
                "maturity_idx": maturity_idx,
            }

        # Ramp-up correction: tranches that haven't opened yet still HOLD
        # their share of initial_capital -- it just sits in cash rather than
        # vanishing from the total. Without this, day-1 equity would read as
        # a single tranche_capital (e.g. 0.1 instead of 1.0), making the
        # first ~hold_days of the curve look like explosive fake growth as
        # tranches "appear," and grossly understating total_return's
        # baseline. This is exactly the bug this comment is guarding against
        # after finding it via a >1000% total_return sanity-check failure.
        n_tranches_not_yet_opened = max(0, n_tranches - (day_idx + 1))
        total_equity = n_tranches_not_yet_opened * tranche_capital
        for t in open_tranches.values():
            total_equity += t["cash"]
            for ticker, pos in t["positions"].items():
                mark_price = _price(close_pivot, date, ticker)
                total_equity += pos["entry_value"] * (mark_price / pos["entry_price"])
        equity_rows.append({"date": date, "equity": total_equity})

    equity_curve = pd.DataFrame(equity_rows).set_index("date")
    trades = pd.DataFrame(trade_log)
    return equity_curve, trades


def simulate_single_batch(
    predictions: pd.DataFrame,
    close_pivot: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    hold_days: int,
    top_n: int = TOP_N,
    initial_capital: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Option B: one non-overlapping batch at a time, fully closed and
    reopened every hold_days trading days. No staggered tranches."""
    trade_log = []
    equity_rows = []

    capital = initial_capital
    positions: dict[str, dict] = {}
    next_rebalance_idx = 0

    for day_idx, date in enumerate(trading_calendar):
        if day_idx == next_rebalance_idx:
            if positions:
                capital = 0.0
                for ticker, pos in positions.items():
                    exit_price = _price(close_pivot, date, ticker)
                    gross_return = exit_price / pos["entry_price"] - 1
                    net_return = gross_return - TRANSACTION_COST_ROUND_TRIP
                    exit_value = pos["entry_value"] * (1 + net_return)
                    capital += exit_value
                    trade_log.append(
                        {
                            "ticker": ticker,
                            "entry_date": pos["entry_date"],
                            "exit_date": date,
                            "entry_price": pos["entry_price"],
                            "exit_price": exit_price,
                            "net_return": net_return,
                            "entry_value": pos["entry_value"],
                            "exit_value": exit_value,
                        }
                    )
                positions = {}

            todays_picks = _top_n_for_date(predictions, date, top_n)
            if len(todays_picks) > 0:
                per_stock_capital = capital / len(todays_picks)
                for ticker in todays_picks["ticker"]:
                    entry_price = _price(close_pivot, date, ticker)
                    positions[ticker] = {
                        "entry_price": entry_price,
                        "entry_date": date,
                        "entry_value": per_stock_capital,
                    }
            next_rebalance_idx = day_idx + hold_days

        total_equity = capital if not positions else 0.0
        for ticker, pos in positions.items():
            mark_price = _price(close_pivot, date, ticker)
            total_equity += pos["entry_value"] * (mark_price / pos["entry_price"])
        equity_rows.append({"date": date, "equity": total_equity})

    equity_curve = pd.DataFrame(equity_rows).set_index("date")
    trades = pd.DataFrame(trade_log)
    return equity_curve, trades


def load_benchmark_equity(trading_calendar: pd.DatetimeIndex, initial_capital: float = 1.0) -> pd.DataFrame:
    """Nifty 500 index (^CRSLDX) buy-and-hold, same 0.1% one-time cost on entry.

    Forward-fills against the index's FULL history (back to 2016) before
    restricting to trading_calendar — reindexing straight to trading_calendar
    and then ffilling would leave the very first date NaN whenever it isn't
    an exact trading day for the index, with nothing earlier in the
    reindexed frame to fill from.
    """
    index_close_full = pd.read_parquet(DATA_RAW_DIR / "^CRSLDX.parquet", columns=["Close"])["Close"]
    combined_dates = index_close_full.index.union(trading_calendar)
    index_close = index_close_full.reindex(combined_dates).ffill().reindex(trading_calendar)

    entry_price = index_close.iloc[0]
    shares_value = initial_capital * (1 - TRANSACTION_COST_ROUND_TRIP)
    equity = shares_value * (index_close / entry_price)
    return pd.DataFrame({"equity": equity})
