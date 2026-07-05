"""Verify the forward-return label uses Close[t+10] and nothing else — not
other future rows, and not a silent NaN->0 coercion for the undefined tail.
"""

import numpy as np
import pandas as pd
import pytest

from src.labeling import forward_returns as fr

HORIZON = fr.FORWARD_HORIZON_DAYS


def _make_synthetic_ohlcv(n_days: int = 60, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n_days)
    price = 100 + np.cumsum(rng.normal(0, 1, n_days))
    price = np.maximum(price, 1.0)
    return pd.DataFrame({"Close": price}, index=dates)


def test_label_matches_manual_formula():
    df = _make_synthetic_ohlcv()
    labels = fr.compute_labels(df)

    for date in labels.index[:10]:
        t = df.index.get_loc(date)
        expected = int(df["Close"].iloc[t + HORIZON] > df["Close"].iloc[t])
        assert labels.loc[date, "target_class"] == expected


def test_tail_rows_are_dropped_not_mislabeled_as_zero():
    """Regression test: a naive `(future_close > close)` comparison alone
    silently evaluates to False for the undefined tail (NaN > x is False in
    pandas), which would mislabel those rows as class 0 instead of dropping
    them. This must not happen.
    """
    df = _make_synthetic_ohlcv()
    labels = fr.compute_labels(df)

    assert len(labels) == len(df) - HORIZON
    undefined_tail_dates = df.index[-HORIZON:]
    assert not any(date in labels.index for date in undefined_tail_dates)


def test_label_depends_only_on_close_at_t_plus_horizon():
    df = _make_synthetic_ohlcv()
    t_idx = 20
    t_date = df.index[t_idx]
    target_date = df.index[t_idx + HORIZON]

    original_label = fr.compute_labels(df).loc[t_date, "target_class"]

    # Shuffle every future value EXCEPT Close[t+horizon] — label must be unchanged.
    rng = np.random.default_rng(3)
    mutated = df.copy()
    other_future_dates = [d for d in df.index[t_idx + 1 :] if d != target_date]
    permuted = rng.permutation(other_future_dates)
    mutated.loc[other_future_dates, "Close"] = df.loc[permuted, "Close"].to_numpy()

    unchanged_label = fr.compute_labels(mutated).loc[t_date, "target_class"]
    assert unchanged_label == original_label

    # Now flip Close[t+horizon] across the current Close[t] — label MUST change,
    # proving this test can actually detect a dependency, not just pass vacuously.
    flipped = df.copy()
    current_close = df.loc[t_date, "Close"]
    flipped.loc[target_date, "Close"] = (
        current_close - 1 if original_label == 1 else current_close + 1
    )
    flipped_label = fr.compute_labels(flipped).loc[t_date, "target_class"]
    assert flipped_label != original_label
