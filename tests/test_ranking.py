"""Verify the ranker returns exactly N stocks, sorted correctly, and skips
tickers with missing features/prices gracefully rather than crashing.
"""

import numpy as np
import pandas as pd
import pytest

from src.models import dataset
from src.ranking import daily_ranker as ranker

TEST_DATE = pd.Timestamp("2024-06-03")


class _StubModel:
    """A fake model whose predicted probability is just the ticker's
    ret_1d value, rescaled to [0, 1] -- lets the test know the exact
    expected ranking order without training a real model.
    """

    def predict_proba(self, X):
        ret_1d = X["ret_1d"].to_numpy()
        proba_up = (ret_1d + 1) / 2  # ret_1d in [-1, 1] -> proba in [0, 1]
        return np.column_stack([1 - proba_up, proba_up])


def _write_ticker(features_dir, raw_dir, ticker, ret_1d_value, include_date=True):
    dates = [TEST_DATE - pd.Timedelta(days=1), TEST_DATE]
    if not include_date:
        dates = [TEST_DATE - pd.Timedelta(days=1)]  # no row for TEST_DATE at all

    feature_row = {col: 0.0 for col in dataset.FEATURE_COLS}
    feature_row["ret_1d"] = ret_1d_value
    features = pd.DataFrame([feature_row for _ in dates], index=pd.DatetimeIndex(dates))
    features.index.name = "Date"
    features.to_parquet(features_dir / f"{ticker}.parquet")

    raw = pd.DataFrame({"Close": [100.0 for _ in dates]}, index=pd.DatetimeIndex(dates))
    raw.index.name = "Date"
    raw.to_parquet(raw_dir / f"{ticker}.parquet")


@pytest.fixture
def universe(tmp_path, monkeypatch):
    features_dir = tmp_path / "features"
    raw_dir = tmp_path / "raw"
    rankings_dir = tmp_path / "rankings"
    features_dir.mkdir()
    raw_dir.mkdir()

    monkeypatch.setattr(ranker, "DATA_FEATURES_DIR", features_dir)
    monkeypatch.setattr(ranker, "DATA_RAW_DIR", raw_dir)
    monkeypatch.setattr(ranker, "DATA_RANKINGS_DIR", rankings_dir)

    # 5 valid tickers with distinct, known ret_1d (-> known ranking order)
    tickers = ["A.NS", "B.NS", "C.NS", "D.NS", "E.NS"]
    ret_values = [0.05, 0.20, -0.10, 0.01, 0.30]
    for ticker, ret in zip(tickers, ret_values):
        _write_ticker(features_dir, raw_dir, ticker, ret)

    # One ticker missing a row for TEST_DATE entirely -- must be skipped, not crash
    _write_ticker(features_dir, raw_dir, "MISSING.NS", 0.99, include_date=False)

    return tickers + ["MISSING.NS"]


def test_rank_stocks_returns_exactly_top_n_sorted_from_valid_universe(universe, capsys):
    ranked = ranker.rank_stocks(TEST_DATE, _StubModel(), top_n=3, tickers=universe)

    assert len(ranked) == 3
    assert list(ranked["ticker"]) == ["E.NS", "B.NS", "A.NS"]  # by descending ret_1d
    assert ranked["predicted_proba"].is_monotonic_decreasing
    assert list(ranked["rank"]) == [1, 2, 3]
    assert "MISSING.NS" not in ranked["ticker"].to_list()

    captured = capsys.readouterr()
    assert "MISSING.NS" in captured.out
    assert "no feature row for this date" in captured.out


def test_rank_stocks_returns_fewer_than_top_n_if_universe_is_smaller(universe):
    small_universe = ["A.NS", "B.NS"]
    ranked = ranker.rank_stocks(TEST_DATE, _StubModel(), top_n=10, tickers=small_universe)

    assert len(ranked) == 2


def test_save_rankings_caches_to_expected_path(universe):
    ranked = ranker.rank_stocks(TEST_DATE, _StubModel(), top_n=3, tickers=universe)
    path = ranker.save_rankings(TEST_DATE, ranked)

    assert path.exists()
    assert path.name == "2024-06-03.parquet"
    reloaded = pd.read_parquet(path)
    assert list(reloaded["ticker"]) == list(ranked["ticker"])
