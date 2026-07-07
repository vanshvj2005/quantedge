"""Rank all Nifty 500 tickers by predicted probability of an up-move, for a
given date, using a trained model.

"Missing features" (per the spec) means: no cached feature file for a
ticker, or no row for the requested date (e.g. the ticker hadn't listed
yet, was delisted, or didn't trade that day) — those tickers are skipped
with a logged warning, never silently dropped. This is distinct from a
feature row that has some individual NaN *values* (warm-up columns like
dist_52w_high) — those are valid input rows that flow through to the model
exactly as they did during training, since both HistGB and XGBoost handle
missing values natively (see Phase 4).
"""

from pathlib import Path

import pandas as pd

from src.models import dataset

DATA_FEATURES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "features"
DATA_RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
DATA_RANKINGS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "rankings"

# Shown alongside the prediction for context — the features with the highest
# permutation importance from Phase 4, consistent across both HistGB and XGBoost.
KEY_FEATURE_COLS = ["dist_52w_low", "ret_20d", "vol_20d", "dist_52w_high", "avg_volume_20d"]


def rank_stocks(
    as_of_date, model, top_n: int = 10, tickers: list[str] | None = None
) -> pd.DataFrame:
    """Rank tickers by model.predict_proba on their as_of_date feature row.

    Returns a DataFrame of exactly top_n rows (or fewer if fewer than top_n
    tickers have valid data for this date), sorted by predicted_proba
    descending, with columns: rank, ticker, predicted_proba, current_price,
    plus KEY_FEATURE_COLS.
    """
    if tickers is None:
        tickers = dataset.tickers_with_features()
    as_of_date = pd.Timestamp(as_of_date)

    rows = []
    skipped = []
    for ticker in tickers:
        feat_path = DATA_FEATURES_DIR / f"{ticker}.parquet"
        raw_path = DATA_RAW_DIR / f"{ticker}.parquet"
        if not feat_path.exists():
            skipped.append((ticker, "no cached feature file"))
            continue

        features = pd.read_parquet(feat_path)
        if as_of_date not in features.index:
            skipped.append((ticker, "no feature row for this date"))
            continue

        raw = pd.read_parquet(raw_path)
        if as_of_date not in raw.index:
            skipped.append((ticker, "no raw price row for this date"))
            continue

        feature_row = features.loc[as_of_date]
        X = feature_row[dataset.FEATURE_COLS].to_frame().T
        predicted_proba = model.predict_proba(X)[0, 1]

        row = {
            "ticker": ticker,
            "predicted_proba": predicted_proba,
            "current_price": raw.loc[as_of_date, "Close"],
        }
        for col in KEY_FEATURE_COLS:
            row[col] = feature_row[col]
        rows.append(row)

    for ticker, reason in skipped:
        print(f"WARNING: skipped {ticker} for {as_of_date.date()}: {reason}")

    if not rows:
        return pd.DataFrame(
            columns=["rank", "ticker", "predicted_proba", "current_price", *KEY_FEATURE_COLS]
        )

    ranked = (
        pd.DataFrame(rows)
        .sort_values("predicted_proba", ascending=False)
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked.head(top_n).reset_index(drop=True)


def save_rankings(as_of_date, ranked: pd.DataFrame) -> Path:
    as_of_date = pd.Timestamp(as_of_date)
    DATA_RANKINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_RANKINGS_DIR / f"{as_of_date.date()}.parquet"
    ranked.to_parquet(path)
    return path


def latest_available_date(tickers: list[str] | None = None) -> pd.Timestamp:
    """The most recent date present across any cached feature file."""
    if tickers is None:
        tickers = dataset.tickers_with_features()
    max_dates = []
    for ticker in tickers:
        feat_path = DATA_FEATURES_DIR / f"{ticker}.parquet"
        index = pd.read_parquet(feat_path, columns=[]).index
        if len(index):
            max_dates.append(index.max())
    return max(max_dates)
