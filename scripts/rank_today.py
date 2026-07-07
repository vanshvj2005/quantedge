"""Phase 5 entrypoint: rank the Nifty 500 universe by predicted up-move
probability for the most recent available trading day.

Defaults to the locked primary model (HistGB) from Phase 4 — it had
slightly better precision@top-decile than XGBoost and, unlike XGBoost's
near-degenerate single-tree result, actually used its full early-stopped
tree count, making it the more sensible default production ranker. Pass
--model xgboost to use the other one instead.

Usage:
    python scripts/rank_today.py [--model histgb|xgboost] [--top-n 10]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import train
from src.ranking import daily_ranker as ranker


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="histgb", choices=["histgb", "xgboost"])
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    model = train.load_latest_model(args.model)
    as_of_date = ranker.latest_available_date()
    print(f"Ranking as of {as_of_date.date()} using {args.model}...")

    ranked = ranker.rank_stocks(as_of_date, model, top_n=args.top_n)
    print(f"\nTop {args.top_n}:")
    print(ranked.to_string(index=False))

    path = ranker.save_rankings(as_of_date, ranked)
    print(f"\nCached to: {path}")


if __name__ == "__main__":
    main()
