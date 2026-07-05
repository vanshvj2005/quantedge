"""Smoke tests for the Phase 1 data pipeline. No network calls — these test
the caching and validation logic against synthetic data, not real fetches.
The full pytest suite (network mocking, edge cases) is built out in Phase 10.
"""

import pandas as pd
import pytest

from src.data_pipeline import fetcher, validator


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(fetcher, "DATA_RAW_DIR", tmp_path)
    monkeypatch.setattr(validator, "DATA_RAW_DIR", tmp_path)
    return tmp_path


def _write_synthetic_ohlcv(path, dates, overrides=None):
    df = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000},
        index=dates,
    )
    df.index.name = "Date"
    for (row_idx, col), value in (overrides or {}).items():
        df.loc[df.index[row_idx], col] = value
    df.to_parquet(path)
    return df


def test_fetch_one_skips_already_cached_ticker(raw_dir):
    dates = pd.bdate_range("2023-01-01", "2023-06-30")
    _write_synthetic_ohlcv(raw_dir / "FAKE.NS.parquet", dates)

    result = fetcher.fetch_one("FAKE.NS")

    assert result.status == "cached"


def test_validator_flags_negative_price(raw_dir):
    dates = pd.bdate_range("2023-01-01", "2023-12-31")
    _write_synthetic_ohlcv(raw_dir / "BADPRICE.NS.parquet", dates, overrides={(5, "Close"): -5.0})

    result = validator.validate_ticker("BADPRICE.NS")

    assert not result.ok
    assert any("negative Close" in issue for issue in result.issues)


def test_validator_passes_clean_data(raw_dir):
    dates = pd.bdate_range("2023-01-01", "2023-12-31")
    _write_synthetic_ohlcv(raw_dir / "CLEAN.NS.parquet", dates)

    result = validator.validate_ticker("CLEAN.NS")

    assert result.ok
    assert result.issues == []
