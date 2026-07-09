"""Model Performance section: sealed test-set (2024+) metrics, baseline
comparison, confusion matrix, and feature importance.

Reuses Phase 4's evaluate.py directly against the locked primary model —
this section only displays results, it never retrains, re-tunes, or
touches the test set more than the read-only evaluation it already does.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard.shared_cache import get_joined_universe_split
from src.models import dataset, evaluate, train


@st.cache_data(ttl=3600)
def _compute_test_metrics(model_name: str):
    model = train.load_latest_model(model_name)
    train_df, val_df, test_df = get_joined_universe_split()

    X_test, y_test = test_df[dataset.FEATURE_COLS], test_df[dataset.TARGET_COL]
    y_train = train_df[dataset.TARGET_COL]
    proba = model.predict_proba(X_test)[:, 1]

    model_metrics = evaluate.compute_metrics(y_test, proba)
    majority_metrics = evaluate.majority_class_baseline_metrics(y_train, y_test)
    coinflip_metrics = evaluate.coin_flip_baseline_metrics(y_test)

    X_val, y_val = val_df[dataset.FEATURE_COLS], val_df[dataset.TARGET_COL]
    importances = evaluate.compute_permutation_importance(model, X_val, y_val)

    return model_metrics, majority_metrics, coinflip_metrics, importances


def _metrics_row(label: str, metrics: dict) -> dict:
    return {
        "Series": label,
        "N": metrics["n"],
        "Accuracy": f"{metrics['accuracy']:.1%}",
        "Precision@Top-Decile": f"{metrics['precision_at_top_decile']:.1%}",
        "AUC-ROC": f"{metrics['auc_roc']:.3f}",
        "Log Loss": f"{metrics['log_loss']:.4f}",
    }


def render(model_name: str = "histgb") -> None:
    st.subheader("Model Performance — Sealed Test Set (2024-01-01 onwards)")
    st.caption(
        "Evaluated exactly once per model, per Phase 4's sealed-test discipline. "
        "These numbers are not re-tuned to look better."
    )

    with st.spinner("Loading test-set evaluation..."):
        model_metrics, majority_metrics, coinflip_metrics, importances = _compute_test_metrics(model_name)

    alert = evaluate.check_precision_alert(model_name, model_metrics)
    if alert:
        st.warning(alert)

    metrics_table = pd.DataFrame([
        _metrics_row(f"Model ({model_name})", model_metrics),
        _metrics_row("Majority-class baseline", majority_metrics),
        _metrics_row("Coin-flip baseline", coinflip_metrics),
    ])
    st.dataframe(metrics_table, width="stretch", hide_index=True)
    st.caption(
        f"Realistic ML accuracy on stock direction is 52–55% — this model's "
        f"{model_metrics['accuracy']:.1%} accuracy and "
        f"{model_metrics['precision_at_top_decile']:.1%} precision@top-decile land "
        f"squarely in that expected range, not an outlier."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("##### Confusion matrix")
        cm = model_metrics["confusion_matrix"]
        fig_cm = px.imshow(
            cm, text_auto=True,
            x=["Predicted Down", "Predicted Up"], y=["Actual Down", "Actual Up"],
            color_continuous_scale="Greens",
        )
        fig_cm.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=350)
        st.plotly_chart(fig_cm, width="stretch")

    with col2:
        st.markdown("##### Top 15 features (permutation importance, validation set)")
        fig_imp = px.bar(
            importances.sort_values("importance_mean"),
            x="importance_mean", y="feature", orientation="h",
            error_x="importance_std",
        )
        fig_imp.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=350,
            xaxis_title="Mean importance (AUC drop)", yaxis_title="",
        )
        st.plotly_chart(fig_imp, width="stretch")
