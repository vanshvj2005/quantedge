"""Train HistGradientBoostingClassifier and XGBoost on the pooled Nifty 500
training set, each early-stopped against the real 2023 validation set.

HistGradientBoostingClassifier.fit() has no way to accept an external
validation set — its own `early_stopping` flag just carves an internal
random slice off of whatever data you feed it. To honor "early stopping on
validation set" literally rather than early-stopping on a random slice of
*training* data, this trains HistGB incrementally via warm_start=True,
evaluating log loss against the real val set after each increment, then
re-fits one clean model at the discovered optimal iteration count (so the
saved model isn't left overshot past its best point by the probing loop).

XGBoost supports an external eval_set natively, so it uses the standard
early_stopping_rounds mechanism directly — no workaround needed.

Both models handle NaN feature values natively (no imputation).
"""

from pathlib import Path

import joblib
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"

RANDOM_STATE = 42
HISTGB_MAX_ITER_CAP = 500
HISTGB_STEP = 25
HISTGB_PATIENCE = 3  # consecutive non-improving evaluations before stopping

XGB_MAX_ESTIMATORS = 500
XGB_EARLY_STOPPING_ROUNDS = 20


def train_histgb_with_manual_early_stopping(X_train, y_train, X_val, y_val):
    """Probe increasing iteration counts via warm_start, tracking val log
    loss, then refit a single clean model at the best iteration found.

    Returns (final_model, best_iter, val_logloss_history).
    """
    probe = HistGradientBoostingClassifier(
        max_iter=HISTGB_STEP, warm_start=True, early_stopping=False,
        random_state=RANDOM_STATE,
    )
    probe.fit(X_train, y_train)

    best_logloss = log_loss(y_val, probe.predict_proba(X_val))
    best_iter = probe.n_iter_
    history = [(best_iter, best_logloss)]
    non_improving = 0

    while probe.n_iter_ < HISTGB_MAX_ITER_CAP and non_improving < HISTGB_PATIENCE:
        probe.max_iter += HISTGB_STEP
        probe.fit(X_train, y_train)
        val_logloss = log_loss(y_val, probe.predict_proba(X_val))
        history.append((probe.n_iter_, val_logloss))

        if val_logloss < best_logloss:
            best_logloss = val_logloss
            best_iter = probe.n_iter_
            non_improving = 0
        else:
            non_improving += 1

    final_model = HistGradientBoostingClassifier(
        max_iter=best_iter, warm_start=False, early_stopping=False,
        random_state=RANDOM_STATE,
    )
    final_model.fit(X_train, y_train)
    return final_model, best_iter, history


def train_xgboost_with_early_stopping(X_train, y_train, X_val, y_val):
    model = xgb.XGBClassifier(
        n_estimators=XGB_MAX_ESTIMATORS,
        early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def save_model(model, name: str, timestamp: str) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}_{timestamp}.pkl"
    joblib.dump(model, path)
    return path


def load_latest_model(name: str):
    """Load the most recently saved models/{name}_*.pkl (sorted by the
    {timestamp} suffix, which is lexicographically sortable by
    construction: %Y%m%d_%H%M%S)."""
    candidates = sorted(MODELS_DIR.glob(f"{name}_*.pkl"))
    if not candidates:
        raise FileNotFoundError(f"No saved model matching models/{name}_*.pkl")
    return joblib.load(candidates[-1])
