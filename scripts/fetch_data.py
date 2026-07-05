"""Phase 1 entrypoint: fetch + validate 10 years of OHLCV for the Nifty 500 universe.

Usage:
    python scripts/fetch_data.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline import fetcher, validator
from src.data_pipeline.nifty500_tickers import NIFTY500_TICKERS


def _disk_usage_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.glob("*.parquet"))


def main() -> None:
    start_time = time.monotonic()

    print(f"Fetching {len(NIFTY500_TICKERS)} tickers (max {fetcher.MAX_CONCURRENT_REQUESTS} concurrent)...")
    results = fetcher.fetch_all(NIFTY500_TICKERS)

    cached = [r for r in results if r.status == "cached"]
    fetched = [r for r in results if r.status == "fetched"]
    skipped = [r for r in results if r.status == "skipped_short_history"]
    failed = [r for r in results if r.status == "failed"]

    elapsed = time.monotonic() - start_time

    print("\n=== Fetch summary ===")
    print(f"Already cached: {len(cached)}")
    print(f"Newly fetched: {len(fetched)}")
    print(f"Skipped (short history): {len(skipped)}")
    print(f"Failed: {len(failed)}")
    for r in skipped:
        print(f"  SKIPPED {r.ticker}: {r.reason}")
    for r in failed:
        print(f"  FAILED  {r.ticker}: {r.reason}")

    successful_tickers = sorted(r.ticker for r in cached + fetched)
    validation_results = validator.validate_all(successful_tickers)
    validator.print_summary(validation_results)

    disk_bytes = _disk_usage_bytes(fetcher.DATA_RAW_DIR)
    print(f"\nDisk usage (data/raw/*.parquet): {disk_bytes / 1_048_576:.1f} MB")
    print(f"Elapsed time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
