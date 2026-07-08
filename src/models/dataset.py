"""Join per-ticker features + labels, concatenate across the universe, and
split by absolute date into train/val/test.

THREE-WAY SPLIT — chronological, non-overlapping:
    train: <= 2022-12-31  (model learns here)
    val:   2023-01-01 to 2023-12-31  (early stopping only)
    test:  2024-01-01 onwards        (SEALED — evaluated once)

Deviation from the idealized spec: the literal train start (2015-01-01)
predates our real data (earliest ~2016-07) — train has no explicit lower
bound here, it's just "everything available up to TRAIN_END." The upper
bounds are unaffected: our data fully covers 2023 (val) and 2024+ (test).

Every ticker's features+labels are joined independently before
concatenation — never computed across tickers, only combined after each
ticker's own frame is complete.
"""

from pathlib import Path

import pandas as pd

DATA_FEATURES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "features"

TRAIN_END = pd.Timestamp("2022-12-31")
VAL_START = pd.Timestamp("2023-01-01")
VAL_END = pd.Timestamp("2023-12-31")
TEST_START = pd.Timestamp("2024-01-01")

FEATURE_COLS = [
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "mom_3m", "mom_6m", "mom_12m",
    "dist_sma20", "dist_sma50", "dist_sma200", "dist_ema12", "dist_ema26",
    "rsi_14", "macd_line", "macd_signal", "macd_hist",
    "bb_pct_b", "vol_20d", "vol_60d",
    "dist_52w_high", "dist_52w_low",
    "avg_volume_20d", "volume_ratio",
]
TARGET_COL = "target_class"


def tickers_with_features() -> list[str]:
    """Every ticker with a cached data/features/{TICKER}.parquet file.

    Excludes any label file, not just the primary "_labels" suffix — ticker
    symbols never contain the substring "_labels", so this stays correct as
    new horizon variants (e.g. "_labels_20d") are added.
    """
    return sorted(
        p.stem for p in DATA_FEATURES_DIR.glob("*.parquet")
        if "_labels" not in p.stem
    )


def load_joined_universe(tickers: list[str] | None = None, labels_suffix: str = "_labels") -> pd.DataFrame:
    """Load every ticker's features+labels, inner-joined on Date (per
    ticker, independently), tagged with a 'ticker' column, and concatenated
    into one long panel frame.

    labels_suffix selects which label file to join against — "_labels" (the
    default, 10-day horizon) or "_labels_20d" for the Phase 6 horizon
    robustness check. Same features either way; only the target differs.
    """
    if tickers is None:
        tickers = tickers_with_features()

    frames = []
    for ticker in tickers:
        feat_path = DATA_FEATURES_DIR / f"{ticker}.parquet"
        label_path = DATA_FEATURES_DIR / f"{ticker}{labels_suffix}.parquet"
        if not (feat_path.exists() and label_path.exists()):
            continue
        features = pd.read_parquet(feat_path)
        labels = pd.read_parquet(label_path)
        joined = features.join(labels, how="inner")
        joined["ticker"] = ticker
        frames.append(joined)

    combined = pd.concat(frames)
    combined.index.name = "Date"
    return combined


def split_by_date(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df.loc[df.index <= TRAIN_END]
    val = df.loc[(df.index >= VAL_START) & (df.index <= VAL_END)]
    test = df.loc[df.index >= TEST_START]

    assert train.index.max() < VAL_START, "LEAKAGE: 2023+ row found in train"
    assert val.index.min() >= VAL_START and val.index.max() <= VAL_END, "LEAKAGE: val out of window"
    assert test.index.min() >= TEST_START, "LEAKAGE: pre-2024 row found in test"
    assert len(train) > 0 and len(val) > 0 and len(test) > 0, "Empty split"

    return train, val, test


def seen_in_training_tickers(train: pd.DataFrame) -> set[str]:
    """Tickers with at least one row in the training set."""
    return set(train["ticker"].unique())
