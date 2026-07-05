"""Prove the feature pipeline has no lookahead bias, using synthetic data
(deterministic, no dependency on real market data being cached).

Two independent techniques, both required by the Phase 2 spec:
  1. Shuffle every row strictly after date d, recompute, and assert the
     feature row AT d is unchanged.
  2. Truncate the frame to <= d and recompute (exercises
     assembler.audit_no_lookahead directly).

A test that can only pass proves nothing, so this file also builds a
deliberately leaky feature (a centered rolling window, which by
construction peeks at future rows) and asserts both techniques correctly
flag it — demonstrating the tests actually have teeth.
"""

import numpy as np
import pandas as pd
import pytest

from src.features import assembler

SPLIT_IDX = 400  # past the warm-up for every rolling window, incl. the 252-day one


def _make_synthetic_ohlcv(n_days: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    price = 100 + np.cumsum(rng.normal(0, 1, n_days))
    price = np.maximum(price, 1.0)
    df = pd.DataFrame(
        {
            "Open": price,
            "High": price * 1.01,
            "Low": price * 0.99,
            "Close": price,
            "Volume": rng.integers(1000, 100_000, n_days),
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


def _leaky_feature(frame: pd.DataFrame) -> pd.DataFrame:
    """A feature that deliberately peeks at future rows via center=True."""
    centered_ma = frame["Close"].rolling(21, center=True).mean()
    return pd.DataFrame({"leaky_centered_ma": centered_ma}, index=frame.index)


def _shuffle_future_and_recompute(df, feature_fn, split_idx, seed=7):
    """Shuffle the VALUES of every row strictly after split_idx (dates stay
    put), recompute features, and return the row at split_idx."""
    rng = np.random.default_rng(seed)
    shuffled = df.copy()
    future_dates = shuffled.index[split_idx + 1 :]
    permuted_dates = rng.permutation(future_dates)
    shuffled.loc[future_dates] = df.loc[permuted_dates].to_numpy()
    return feature_fn(shuffled).iloc[split_idx]


def test_real_features_unchanged_when_future_is_shuffled():
    df = _make_synthetic_ohlcv()

    original_row = assembler.assemble_features(df).iloc[SPLIT_IDX]
    shuffled_row = _shuffle_future_and_recompute(df, assembler.assemble_features, SPLIT_IDX)

    pd.testing.assert_series_equal(original_row, shuffled_row)


def test_shuffle_technique_catches_a_deliberately_leaky_feature():
    df = _make_synthetic_ohlcv()

    original_row = _leaky_feature(df).iloc[SPLIT_IDX]
    shuffled_row = _shuffle_future_and_recompute(df, _leaky_feature, SPLIT_IDX)

    assert not original_row.equals(shuffled_row), (
        "Expected the centered-window feature to change when future values "
        "are shuffled — if it didn't, this test can't tell leaky features "
        "from safe ones."
    )


def test_truncation_audit_passes_on_real_features():
    df = _make_synthetic_ohlcv()
    assembler.audit_no_lookahead(df)  # should not raise


def test_truncation_audit_catches_a_leaky_feature(monkeypatch):
    df = _make_synthetic_ohlcv()
    monkeypatch.setattr(assembler, "assemble_features", _leaky_feature)

    with pytest.raises(AssertionError, match="Lookahead detected"):
        assembler.audit_no_lookahead(df)
