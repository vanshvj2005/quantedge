"""Combine returns + technical + volume features per ticker, run the
leak-proofing truncation audit, and cache the result to
data/features/{TICKER}.parquet.

Every ticker is processed independently: assemble_features() takes one
ticker's raw OHLCV frame and returns one ticker's feature frame. Nothing here
ever concatenates multiple tickers before this point, so there's no way for
one ticker's rolling window to bleed into another's.
"""

from pathlib import Path

import pandas as pd

from . import returns, technical, volume

DATA_RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
DATA_FEATURES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "features"
SKIPPED_LOG_PATH = DATA_FEATURES_DIR / "_skipped.txt"

MIN_HISTORY_TRADING_DAYS = 500
AUDIT_SAMPLE_COUNT = 8


def assemble_features(df: pd.DataFrame) -> pd.DataFrame:
    """Combine every feature group for one ticker's raw OHLCV frame."""
    return pd.concat(
        [
            returns.compute_returns(df),
            technical.compute_all(df),
            volume.compute_volume_features(df),
        ],
        axis=1,
    )


def audit_no_lookahead(df: pd.DataFrame, n_samples: int = AUDIT_SAMPLE_COUNT) -> None:
    """Recompute features on frames truncated to <= d, for n_samples spaced
    sample dates d, and assert the truncated computation's last row exactly
    matches the full-history computation's row at d.

    This doesn't trust a `.shift(1)` comment anywhere — it proves the
    "backward-looking only" constraint by literally removing every row after
    d and checking nothing changes. Raises AssertionError naming the exact
    offending columns if any feature's value depends on future data.
    """
    full_features = assemble_features(df)
    candidate_dates = full_features.dropna().index
    if len(candidate_dates) == 0:
        return  # caller already gates on MIN_HISTORY_TRADING_DAYS before calling this

    step = max(1, len(candidate_dates) // n_samples)
    sample_dates = candidate_dates[::step][:n_samples]

    leaking_columns = set()
    for sample_date in sample_dates:
        truncated_df = df.loc[:sample_date]
        truncated_features = assemble_features(truncated_df)

        full_row = full_features.loc[sample_date]
        truncated_row = truncated_features.iloc[-1]

        both_nan = full_row.isna() & truncated_row.isna()
        mismatch = ~((full_row == truncated_row) | both_nan)
        if mismatch.any():
            leaking_columns.update(full_row.index[mismatch].tolist())

    assert not leaking_columns, (
        f"Lookahead detected in columns: {sorted(leaking_columns)} — "
        f"a feature's value changed when future rows were truncated away."
    )


def build_features_for_ticker(ticker: str) -> str:
    """Build and cache one ticker's features. Returns 'built' or
    'skipped_short_history'. Raises AssertionError (uncaught, aborts the run)
    if the lookahead audit fails — that's a real bug, not a normal outcome.
    """
    raw_path = DATA_RAW_DIR / f"{ticker}.parquet"
    df = pd.read_parquet(raw_path)

    if len(df) < MIN_HISTORY_TRADING_DAYS:
        return "skipped_short_history"

    audit_no_lookahead(df)

    features = assemble_features(df)
    DATA_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    features.to_parquet(DATA_FEATURES_DIR / f"{ticker}.parquet")
    return "built"


def build_all(tickers: list[str]) -> dict[str, list[str]]:
    """Build features for every ticker that has a cached raw file. Tickers
    with no raw file yet are silently skipped here (fetcher.py's own failure
    log already accounts for them); tickers with insufficient history are
    logged by name to data/features/_skipped.txt.
    """
    outcomes = {"built": [], "skipped_short_history": []}
    for ticker in tickers:
        raw_path = DATA_RAW_DIR / f"{ticker}.parquet"
        if not raw_path.exists():
            continue
        status = build_features_for_ticker(ticker)
        outcomes[status].append(ticker)

    DATA_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(SKIPPED_LOG_PATH, "w") as f:
        for ticker in outcomes["skipped_short_history"]:
            rows = len(pd.read_parquet(DATA_RAW_DIR / f"{ticker}.parquet"))
            f.write(f"{ticker}\t{rows} rows (< {MIN_HISTORY_TRADING_DAYS} minimum)\n")

    return outcomes
