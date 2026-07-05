"""Phase 3 entrypoint: build forward-return labels for every cached ticker.

Usage:
    python scripts/build_labels.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline.nifty500_tickers import NIFTY500_TICKERS
from src.labeling import forward_returns


def main() -> None:
    start_time = time.monotonic()

    print(f"Building labels for up to {len(NIFTY500_TICKERS)} tickers...")
    built = forward_returns.build_all(NIFTY500_TICKERS)

    elapsed = time.monotonic() - start_time
    print(f"\nLabeled: {len(built)} tickers")
    print(f"Elapsed time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
