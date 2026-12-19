"""Data-drift section — reuses ml.drift.detect_drift."""

import json
import os

import altair as alt
import pandas as pd
import streamlit as st

from backend.app.core.config import settings
from ml.common import EVALUATION_DIR
from ml.drift.detect_drift import (
    MIN_SAMPLES,
    MODERATE,
    SIGNIFICANT,
    drift_report,
    load_predictions,
)
from theme import badge, kpi_card, section


def _severity(psi):
    if psi >= SIGNIFICANT:
        return "Significant"
    if psi >= MODERATE:
        return "Moderate"
    return "No significant drift"


def render_drift():
    section(
        "Data Drift",
        "Population Stability Index per feature vs the training-time baseline.",
    )

    log_path = settings.PREDICTION_LOG_PATH
    ref_path = EVALUATION_DIR / "reference_stats.json"

    if not os.path.exists(log_path):
        st.info(
            "No prediction log yet — drift is checked once predictions are recorded."
        )
        return

    try:
        df = load_predictions(log_path, limit=1000)
    except Exception as exc:
        st.error(f"Could not read the prediction log: {exc}")
        return

    if df.empty:
        st.info("Prediction log is empty.")
        return

    n = len(df)
    kpi_card("Predictions logged", str(n), sub=f"minimum {MIN_SAMPLES}")

    if not os.path.exists(ref_path):
        st.warning(
            "Reference statistics missing — generate them with "
            "`python -m ml.evaluation.reference_stats`."
        )
        return

    if n < MIN_SAMPLES:
        st.info(
            f"Only {n} predictions logged (need {MIN_SAMPLES}); "
            "drift check skipped."
        )
        return

    try:
        with open(ref_path) as f:
            reference_stats = json.load(f)
        report = drift_report(df, reference_stats)
    except Exception as exc:
        st.error(f"Drift computation failed: {exc}")
        return

    rows = [
        {"Feature": feature, "PSI": psi, "Severity": _severity(psi)}
        for feature, psi in report.items()
    ]
    rows.sort(key=lambda r: -r["PSI"])
    frame = pd.DataFrame(rows)

    color_scale = alt.Scale(
        domain=["No significant drift", "Moderate", "Significant"],
        range=["#16A34A", "#D97706", "#DC2626"],
    )
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("PSI:Q", title="PSI"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            color=alt.Color(
                "Severity:N",
                scale=color_scale,
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=["Feature", "PSI", "Severity"],
        )
        .properties(height=max(180, 44 * len(frame)))
    )
    st.altair_chart(chart, use_container_width=True)

    table = frame.copy()
    table["PSI"] = table["PSI"].round(4)
    st.dataframe(table, width="stretch", hide_index=True)

    st.caption(
        f"Thresholds: no significant drift < {MODERATE} · "
        f"moderate {MODERATE}–{SIGNIFICANT} · significant ≥ {SIGNIFICANT}"
    )

    n_sig = sum(1 for r in rows if r["Severity"] == "Significant")
    n_mod = sum(1 for r in rows if r["Severity"] == "Moderate")
    if n_sig:
        st.warning(f"{n_sig} feature(s) show significant drift.")
    elif n_mod:
        badge(f"{n_mod} feature(s) show moderate drift", "warning")
    else:
        badge("No significant drift", "success")
