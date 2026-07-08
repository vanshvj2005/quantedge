"""Binary forward-return label: will the stock be higher 10 trading days
from now?

    target_class[t] = 1  if  Close[t+10] > Close[t]
                       0  otherwise

Pure direction, no magnitude threshold (unlike the v1 project's +3% rule) —
this is the v2 spec's simpler target.

Labels are computed straight from data/raw/ Close prices — this module has
no import dependency on src.features at all, so there's no code path by
which label computation could ever touch a feature value, or vice versa.
Combined with storing labels in a separate _labels.parquet file, it's
structurally impossible for a feature-engineering bug to leak label data
into a feature, or a labeling bug to leak feature data into a label.
"""

from pathlib import Path

import pandas as pd

DATA_RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
DATA_FEATURES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "features"

FORWARD_HORIZON_DAYS = 10


def compute_labels(df: pd.DataFrame, horizon: int = FORWARD_HORIZON_DAYS) -> pd.DataFrame:
    """Compute target_class for one ticker's raw OHLCV frame.

    The last `horizon` rows have no Close[t+horizon] to compare against.
    `future_close > close` alone would silently evaluate to False (not NaN)
    for those rows via pandas' NaN-comparison behavior, coercing them to
    class 0 — an actual bug seen in the v1 project's history. Here the tail
    is explicitly reset to <NA> before dropping, so those rows are removed
    outright rather than mislabeled.
    """
    close = df["Close"]
    future_close = close.shift(-horizon)

    target = (future_close > close).astype("Int64")
    target[future_close.isna()] = pd.NA

    labels = pd.DataFrame({"target_class": target}, index=df.index).dropna()
    labels["target_class"] = labels["target_class"].astype(int)
    return labels


def build_labels_for_ticker(
    ticker: str, horizon: int = FORWARD_HORIZON_DAYS, suffix: str = "_labels"
) -> None:
    df = pd.read_parquet(DATA_RAW_DIR / f"{ticker}.parquet")
    labels = compute_labels(df, horizon=horizon)
    DATA_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(DATA_FEATURES_DIR / f"{ticker}{suffix}.parquet")


def build_all(
    tickers: list[str], horizon: int = FORWARD_HORIZON_DAYS, suffix: str = "_labels"
) -> list[str]:
    """Build labels for every ticker with a cached raw file. Returns the list
    of tickers actually labeled.

    horizon/suffix let this build an alternate-horizon label set (e.g. the
    Phase 6 20-day robustness check: horizon=20, suffix="_labels_20d")
    without touching the primary 10-day _labels.parquet files.
    """
    built = []
    for ticker in tickers:
        raw_path = DATA_RAW_DIR / f"{ticker}.parquet"
        if not raw_path.exists():
            continue
        build_labels_for_ticker(ticker, horizon=horizon, suffix=suffix)
        built.append(ticker)
    return built
