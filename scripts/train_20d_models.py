"""Phase 6 horizon robustness check: train HistGB + XGBoost on the 20-day
forward-return labels, using the exact same time-based split as the primary
10-day models. Saved as histgb_20d_*.pkl / xgboost_20d_*.pkl so they don't
collide with (or get confused for) the primary 10-day models.

Usage:
    python scripts/train_20d_models.py
"""

import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import dataset, train


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("Loading joined universe (20-day labels)...")
    df = dataset.load_joined_universe(labels_suffix="_labels_20d")
    train_df, val_df, test_df = dataset.split_by_date(df)
    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    X_train, y_train = train_df[dataset.FEATURE_COLS], train_df[dataset.TARGET_COL]
    X_val, y_val = val_df[dataset.FEATURE_COLS], val_df[dataset.TARGET_COL]

    print("\nTraining HistGB-20d (manual warm-start early stopping)...")
    t0 = time.monotonic()
    histgb_model, histgb_best_iter, histgb_history = train.train_histgb_with_manual_early_stopping(
        X_train, y_train, X_val, y_val
    )
    print(f"HistGB-20d best_iter={histgb_best_iter} history={histgb_history} ({time.monotonic()-t0:.1f}s)")

    print("\nTraining XGBoost-20d (native eval_set early stopping)...")
    t0 = time.monotonic()
    xgb_model = train.train_xgboost_with_early_stopping(X_train, y_train, X_val, y_val)
    print(f"XGBoost-20d best_iteration={xgb_model.best_iteration} ({time.monotonic()-t0:.1f}s)")

    histgb_path = train.save_model(histgb_model, "histgb_20d", timestamp)
    xgb_path = train.save_model(xgb_model, "xgboost_20d", timestamp)
    print(f"\nSaved: {histgb_path} ({histgb_path.stat().st_size / 1_048_576:.2f} MB)")
    print(f"Saved: {xgb_path} ({xgb_path.stat().st_size / 1_048_576:.2f} MB)")


if __name__ == "__main__":
    main()
