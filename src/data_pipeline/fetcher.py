"""Fetch 10 years of daily OHLCV for the Nifty 500 universe via yfinance.

Caches each ticker to data/raw/{TICKER}.parquet. Tickers with too little
trading history (delisted, recently listed, or a bad yfinance response) are
skipped and logged to data/raw/_failed.txt rather than aborting the run.
"""

import datetime
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
FAILED_LOG_PATH = DATA_RAW_DIR / "_failed.txt"

MAX_CONCURRENT_REQUESTS = 5
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 2
MIN_TRADING_DAYS = 100
LOOKBACK_YEARS = 10


@dataclass
class FetchResult:
    ticker: str
    status: str  # "cached" | "fetched" | "skipped_short_history" | "failed"
    rows: int = 0
    reason: str = ""


def _cache_path(ticker: str) -> Path:
    return DATA_RAW_DIR / f"{ticker}.parquet"


def _download_with_retry(ticker: str, start: datetime.date, end: datetime.date) -> pd.DataFrame:
    """Download OHLCV for one ticker, retrying with exponential backoff.

    yfinance raises on some failures and just returns an empty DataFrame on
    others (e.g. a delisted ticker) — both are treated as a failed attempt
    here, since a transient network hiccup and a genuinely-empty response
    look identical from the caller's side.
    """
    last_error = "unknown error"
    for attempt in range(MAX_RETRIES):
        try:
            df = yf.download(ticker, start=start, end=end, progress=False)
            if df is not None and not df.empty:
                return df
            last_error = "empty response"
        except Exception as exc:  # yfinance can raise several different exception types
            last_error = str(exc)
        if attempt < MAX_RETRIES - 1:
            time.sleep(BACKOFF_BASE_SECONDS * (2 ** attempt))
    raise RuntimeError(f"no data after {MAX_RETRIES} attempts ({last_error})")


def fetch_one(ticker: str) -> FetchResult:
    """Fetch and cache a single ticker. Safe to call from multiple threads."""
    cache_path = _cache_path(ticker)
    if cache_path.exists():
        # TODO: this is a hard skip for Phase 1 (spec: "skips already-cached
        # files"). A later phase's daily-run entrypoint should replace this
        # with an incremental refresh (fetch only rows newer than the
        # cached max date) instead of skipping the ticker entirely.
        return FetchResult(ticker, "cached")

    end = datetime.date.today()
    start = end - datetime.timedelta(days=LOOKBACK_YEARS * 365)

    try:
        df = _download_with_retry(ticker, start, end)
    except RuntimeError as exc:
        return FetchResult(ticker, "failed", reason=str(exc))

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if len(df) < MIN_TRADING_DAYS:
        return FetchResult(
            ticker,
            "skipped_short_history",
            rows=len(df),
            reason=f"only {len(df)} trading days (< {MIN_TRADING_DAYS} minimum)",
        )

    df.index.name = "Date"
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    return FetchResult(ticker, "fetched", rows=len(df))


def fetch_all(tickers: list[str], max_workers: int = MAX_CONCURRENT_REQUESTS) -> list[FetchResult]:
    """Fetch every ticker in a bounded thread pool, then write the failure log.

    yfinance calls are blocking I/O, so a thread pool (rather than asyncio)
    is the direct way to cap concurrency at MAX_CONCURRENT_REQUESTS.
    """
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_one, ticker): ticker for ticker in tickers}
        for future in as_completed(futures):
            results.append(future.result())

    _write_failed_log(results)
    return results


def _write_failed_log(results: list[FetchResult]) -> None:
    """Log every failed/skipped ticker by name and reason — never silent."""
    problem_results = [r for r in results if r.status in ("failed", "skipped_short_history")]
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(FAILED_LOG_PATH, "w") as f:
        for r in problem_results:
            f.write(f"{r.ticker}\t{r.status}\t{r.reason}\n")
