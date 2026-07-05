"""Phase 2 entrypoint: build the leak-audited feature set for every cached ticker.

Usage:
    python scripts/build_features.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline.nifty500_tickers import NIFTY500_TICKERS
from src.features import assembler


def main() -> None:
    start_time = time.monotonic()

    print(f"Building features for up to {len(NIFTY500_TICKERS)} tickers...")
    outcomes = assembler.build_all(NIFTY500_TICKERS)

    elapsed = time.monotonic() - start_time

    print("\n=== Feature build summary ===")
    print(f"Built: {len(outcomes['built'])}")
    print(f"Skipped (short history, < {assembler.MIN_HISTORY_TRADING_DAYS} rows): "
          f"{len(outcomes['skipped_short_history'])}")
    for ticker in outcomes["skipped_short_history"]:
        print(f"  SKIPPED {ticker}")

    print(f"\nElapsed time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
