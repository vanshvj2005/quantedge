"""Phase 4 entrypoint: train HistGB + XGBoost, evaluate once on the sealed
test set, with a seen-in-training vs. test-only ticker breakout.

Usage:
    python scripts/train_and_evaluate.py
"""

import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import dataset, evaluate, train

REPORT_COLUMNS = ["model", "n", "accuracy", "precision_at_top_decile", "auc_roc", "log_loss"]


def _round_metrics(label: str, metrics: dict) -> dict:
    return {
        "model": label,
        "n": metrics["n"],
        "accuracy": round(metrics["accuracy"], 4),
        "precision_at_top_decile": round(metrics["precision_at_top_decile"], 4),
        "auc_roc": round(metrics["auc_roc"], 4),
        "log_loss": round(metrics["log_loss"], 4),
    }


def _print_subset_report(subset_name: str, results: dict) -> None:
    print(f"\n### {subset_name}\n")
    rows = [
        _round_metrics("Model", results["model"]),
        _round_metrics("Majority-class baseline", results["majority_class_baseline"]),
        _round_metrics("Coin-flip baseline", results["coin_flip_baseline"]),
    ]
    print(evaluate.format_markdown_table(rows, REPORT_COLUMNS))
    print(f"\nConfusion matrix (model): {results['model']['confusion_matrix']}")


def main() -> None:
    start_time = time.monotonic()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("Loading joined universe...")
    df = dataset.load_joined_universe()
    train_df, val_df, test_df = dataset.split_by_date(df)
    seen_tickers = dataset.seen_in_training_tickers(train_df)
    all_tickers = set(df["ticker"].unique())
    unseen_tickers = sorted(all_tickers - seen_tickers)

    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    print(f"Seen-in-training tickers: {len(seen_tickers)}")
    print(f"Test-only tickers ({len(unseen_tickers)}): {unseen_tickers}")

    X_train, y_train = train_df[dataset.FEATURE_COLS], train_df[dataset.TARGET_COL]
    X_val, y_val = val_df[dataset.FEATURE_COLS], val_df[dataset.TARGET_COL]

    print("\nTraining HistGB (manual warm-start early stopping)...")
    t0 = time.monotonic()
    histgb_model, histgb_best_iter, histgb_history = train.train_histgb_with_manual_early_stopping(
        X_train, y_train, X_val, y_val
    )
    print(f"HistGB best_iter={histgb_best_iter} history={histgb_history} ({time.monotonic()-t0:.1f}s)")

    print("\nTraining XGBoost (native eval_set early stopping)...")
    t0 = time.monotonic()
    xgb_model = train.train_xgboost_with_early_stopping(X_train, y_train, X_val, y_val)
    print(f"XGBoost best_iteration={xgb_model.best_iteration} ({time.monotonic()-t0:.1f}s)")

    histgb_path = train.save_model(histgb_model, "histgb", timestamp)
    xgb_path = train.save_model(xgb_model, "xgboost", timestamp)
    print(f"\nSaved: {histgb_path} ({histgb_path.stat().st_size / 1_048_576:.1f} MB)")
    print(f"Saved: {xgb_path} ({xgb_path.stat().st_size / 1_048_576:.1f} MB)")

    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  SEALED 2024+ TEST EVALUATION — ONE-SHOT, FINAL                   ║
    # ║  Running this block more than once to "improve the match" is     ║
    # ║  forbidden leakage — a bad result here is reported, not re-run.  ║
    # ╚══════════════════════════════════════════════════════════════════╝
    test_seen = test_df[test_df["ticker"].isin(seen_tickers)]
    test_unseen = test_df[~test_df["ticker"].isin(seen_tickers)]

    for model_name, model in [("HistGB", histgb_model), ("XGBoost", xgb_model)]:
        print(f"\n{'='*70}\n{model_name} — TEST SET RESULTS (2024-01-01 onwards)\n{'='*70}")

        overall = evaluate.evaluate_on_subset(model, test_df, dataset.FEATURE_COLS, dataset.TARGET_COL, y_train)
        _print_subset_report("Overall test set", overall)

        alert = evaluate.check_precision_alert(model_name, overall["model"])
        if alert:
            print(f"\n{alert}")

        seen_results = evaluate.evaluate_on_subset(model, test_seen, dataset.FEATURE_COLS, dataset.TARGET_COL, y_train)
        _print_subset_report(f"Subset A — seen-in-training tickers (n_tickers={len(seen_tickers)})", seen_results)

        unseen_results = evaluate.evaluate_on_subset(model, test_unseen, dataset.FEATURE_COLS, dataset.TARGET_COL, y_train)
        _print_subset_report(f"Subset B — test-only tickers (n_tickers={len(unseen_tickers)})", unseen_results)

        print(f"\nTop 15 features by permutation importance (validation set only, {model_name}):")
        importances = evaluate.compute_permutation_importance(model, X_val, y_val)
        print(importances.to_string(index=False))

    print(f"\nTotal elapsed: {time.monotonic() - start_time:.1f}s")


if __name__ == "__main__":
    main()
