"""Verify the backtest simulator's capital accounting, using synthetic data
with known, hand-computable outcomes.
"""

import numpy as np
import pandas as pd
import pytest

from src.backtest import simulator

HOLD_DAYS = 5
TICKERS = ["A.NS", "B.NS", "C.NS", "D.NS"]
RATES = {"A.NS": 0.01, "B.NS": 0.0, "C.NS": -0.01, "D.NS": 0.005}
PROBA = {"A.NS": 0.9, "D.NS": 0.7, "B.NS": 0.5, "C.NS": 0.3}  # constant rank order: A > D > B > C


def _make_synthetic_market(n_days: int = 20):
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    close_pivot = pd.DataFrame(
        {t: 100 * (1 + r) ** np.arange(n_days) for t, r in RATES.items()}, index=dates
    )
    rows = [{"ticker": t, "predicted_proba": PROBA[t]} for d in dates for t in TICKERS]
    predictions = pd.DataFrame(rows, index=[d for d in dates for _ in TICKERS])
    return dates, close_pivot, predictions


def test_staggered_ramp_up_equity_equals_initial_capital():
    """Regression test: undeployed tranche capital during the ramp-up must
    sit in cash as part of total equity, not vanish. Before the fix, day-1
    equity read as a single tranche_capital (0.2 for hold_days=5) instead of
    the true initial_capital (1.0), which inflated total_return ~5x.
    """
    dates, close_pivot, predictions = _make_synthetic_market()
    equity, _ = simulator.simulate_staggered_tranches(
        predictions, close_pivot, dates, hold_days=HOLD_DAYS, top_n=4, initial_capital=1.0
    )

    assert equity["equity"].iloc[0] == pytest.approx(1.0)


def test_staggered_trade_count_and_holding_period():
    dates, close_pivot, predictions = _make_synthetic_market()
    _, trades = simulator.simulate_staggered_tranches(
        predictions, close_pivot, dates, hold_days=HOLD_DAYS, top_n=4
    )

    assert len(trades) == (20 - HOLD_DAYS) * 4  # one closed trade per stock per matured tranche

    date_list = list(dates)
    gaps = trades.apply(
        lambda r: date_list.index(r["exit_date"]) - date_list.index(r["entry_date"]), axis=1
    )
    assert (gaps == HOLD_DAYS).all()


def test_single_batch_no_overlap_and_full_capital_each_cycle():
    dates, close_pivot, predictions = _make_synthetic_market()
    equity, trades = simulator.simulate_single_batch(
        predictions, close_pivot, dates, hold_days=HOLD_DAYS, top_n=4, initial_capital=1.0
    )

    assert equity["equity"].iloc[0] == pytest.approx(1.0)
    # 3 full cycles complete within a 20-day window with hold_days=5
    # (rebalances at day 0, 5, 10, 15 -- day 15's batch is still open at day 19)
    assert len(trades) == 3 * 4

    # each closed trade's entry_value is exactly 1/4 of that cycle's starting capital,
    # i.e. no leftover/overlapping capital from a prior cycle
    first_cycle_trades = trades[trades["entry_date"] == dates[0]]
    assert np.allclose(first_cycle_trades["entry_value"], 0.25)
