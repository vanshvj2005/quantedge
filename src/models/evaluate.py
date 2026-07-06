"""Test-set evaluation: metrics for both trained models plus the two
baselines, with a seen-in-training vs. test-only ticker breakout.

Per the spec's sealed-test discipline, everything in this module should be
called exactly once per model per project iteration — this file computes
metrics, it doesn't tune anything.

Hard guard: precision@top-decile > 65% is flagged as likely leakage rather
than reported as a win (realistic values are 53-60%).
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, roc_auc_score

PRECISION_AT_TOP_DECILE_ALERT_THRESHOLD = 0.65
PERMUTATION_IMPORTANCE_REPEATS = 5
PERMUTATION_IMPORTANCE_TOP_N = 15


def precision_at_top_decile(y_true: pd.Series, y_proba: np.ndarray) -> tuple[float, int]:
    """Precision among the top 10% highest-predicted-probability rows."""
    n = len(y_true)
    top_n = max(1, n // 10)
    top_idx = np.argsort(y_proba)[-top_n:]
    y_true_arr = np.asarray(y_true)
    precision = y_true_arr[top_idx].mean()
    return float(precision), top_n


def compute_metrics(y_true: pd.Series, y_proba: np.ndarray) -> dict:
    y_pred = (y_proba >= 0.5).astype(int)
    precision_top_decile, top_decile_n = precision_at_top_decile(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba) if len(set(y_true)) > 1 else float("nan")
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_at_top_decile": precision_top_decile,
        "top_decile_n": top_decile_n,
        "auc_roc": auc,
        "log_loss": log_loss(y_true, y_proba, labels=[0, 1]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def majority_class_baseline_metrics(y_train: pd.Series, y_eval: pd.Series) -> dict:
    majority_class = int(y_train.mean() >= 0.5)
    y_proba = np.full(len(y_eval), float(majority_class))
    return compute_metrics(y_eval, y_proba)


def coin_flip_baseline_metrics(y_eval: pd.Series) -> dict:
    y_proba = np.full(len(y_eval), 0.5)
    return compute_metrics(y_eval, y_proba)


def check_precision_alert(model_name: str, metrics: dict) -> str | None:
    """Returns a warning string if precision@top-decile exceeds the
    suspicious threshold, else None."""
    precision = metrics["precision_at_top_decile"]
    if precision > PRECISION_AT_TOP_DECILE_ALERT_THRESHOLD:
        return (
            f"⚠ {model_name}: precision@top-decile = {precision:.1%} "
            f"(> {PRECISION_AT_TOP_DECILE_ALERT_THRESHOLD:.0%} threshold). "
            f"This looks too good. Possible leakage — investigate before "
            f"reporting: (1) features that don't shift, (2) test rows in "
            f"training, (3) hyperparameter tuning on test, (4) any code "
            f"path that read test data before this evaluation step."
        )
    return None


def evaluate_on_subset(model, df_subset: pd.DataFrame, feature_cols: list[str], target_col: str, y_train: pd.Series) -> dict:
    """Model metrics plus both baselines, all computed on the same subset."""
    X = df_subset[feature_cols]
    y = df_subset[target_col]
    y_proba = model.predict_proba(X)[:, 1]

    return {
        "model": compute_metrics(y, y_proba),
        "majority_class_baseline": majority_class_baseline_metrics(y_train, y),
        "coin_flip_baseline": coin_flip_baseline_metrics(y),
    }


def compute_permutation_importance(model, X_val: pd.DataFrame, y_val: pd.Series) -> pd.DataFrame:
    """Permutation importance on the validation set only (never test) —
    used for both models since HistGradientBoostingClassifier has no
    .feature_importances_ attribute, unlike XGBoost, so this is the one
    method that's directly comparable across both.
    """
    result = permutation_importance(
        model, X_val, y_val,
        n_repeats=PERMUTATION_IMPORTANCE_REPEATS,
        random_state=42,
        scoring="roc_auc",
    )
    importances = pd.DataFrame(
        {"feature": X_val.columns, "importance_mean": result.importances_mean,
         "importance_std": result.importances_std}
    ).sort_values("importance_mean", ascending=False)
    return importances.head(PERMUTATION_IMPORTANCE_TOP_N).reset_index(drop=True)


def format_markdown_table(rows: list[dict], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = "\n".join(
        "| " + " | ".join(str(row.get(col, "")) for col in columns) + " |"
        for row in rows
    )
    return "\n".join([header, separator, body])
