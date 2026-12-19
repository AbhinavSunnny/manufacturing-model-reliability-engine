"""Manufacturing Model Reliability Engine — Streamlit dashboard (light enterprise theme)."""

import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _APP_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import streamlit as st

from api_client import (
    ApiError,
    counter_sum,
    gauge_map,
    health,
    histogram_stats,
    metrics,
    predict,
    prometheus_query_range,
    ready,
)
from drift_view import render_drift
from registry_view import render_registry
from theme import badge, inject_css, kpi_card, section

st.set_page_config(
    page_title="MRE — Model Reliability Engine",
    page_icon="🏭",
    layout="wide",
)
inject_css()

# Sidebar navigation.
with st.sidebar:
    st.markdown("### MRE Dashboard")
    st.caption("Manufacturing Model Reliability Engine")
    page = st.radio(
        "Navigation",
        ["Overview", "Predict", "Metrics", "Drift", "Model Registry"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        "<p style='font-size:0.8rem;color:#64748B;'>Monitoring: "
        "<a href='http://localhost:3000'>Grafana</a> · "
        "<a href='http://localhost:9090'>Prometheus</a><br>"
        "API docs: <a href='http://localhost:8000/docs'>/docs</a></p>",
        unsafe_allow_html=True,
    )

st.title("Model Reliability Engine")
st.caption("Serving, monitoring, drift, and model governance")


def _load_serving_state():
    """Fetch health/readiness/metrics once, tolerating each failure independently."""
    state = {"api_ok": False, "ready": None, "deps": {}, "m": {}, "metrics_ok": False}
    try:
        health()
        state["api_ok"] = True
    except ApiError:
        pass
    try:
        body, code = ready()
        state["ready"] = body
        state["ready_code"] = code
        state["deps"] = body.get("dependencies", {})
    except ApiError:
        pass
    try:
        state["m"] = metrics()
        state["metrics_ok"] = True
    except ApiError:
        pass
    return state


def render_overview():
    section("Overview", "Service and model health at a glance.")
    s = _load_serving_state()

    m = s["m"]
    total_preds = counter_sum(m, "mre_predictions_total") if s["metrics_ok"] else None
    errors = counter_sum(m, "mre_prediction_errors_total") if s["metrics_ok"] else None
    latency = histogram_stats(m, "mre_prediction_latency_seconds") if s["metrics_ok"] else {}
    avg_lat = (
        round(sum(x["avg"] for x in latency.values()) / len(latency), 4)
        if latency
        else None
    )

    ready_body = s["ready"] or {}
    ready_status = ready_body.get("status", "unknown") if s["ready"] else "unavailable"
    degraded = ready_body.get("degraded", False)

    if s["ready_code"] == 200 and not degraded:
        ready_tone = "success"
    elif s["ready_code"] == 200:
        ready_tone = "warning"
    else:
        ready_tone = "failure"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(
            "API",
            "Connected" if s["api_ok"] else "Unreachable",
            tone="success" if s["api_ok"] else "failure",
        )
    with c2:
        kpi_card(
            "Readiness",
            ready_status,
            sub="degraded" if degraded else None,
            tone=ready_tone,
        )
    with c3:
        kpi_card(
            "Predictions",
            str(total_preds) if total_preds is not None else "—",
            sub="total served",
        )
    with c4:
        kpi_card(
            "Avg latency",
            f"{avg_lat * 1000:.1f} ms" if avg_lat is not None else "—",
            sub="per inference",
        )

    deps = s["deps"]
    primary = deps.get("primary_model", "unknown")
    backup = deps.get("backup_model", "unknown")
    c1, c2 = st.columns(2)
    with c1:
        kpi_card(
            "Primary model (RF)",
            primary,
            tone="success" if primary == "healthy" else "failure",
        )
    with c2:
        kpi_card(
            "Backup model (XGB)",
            backup,
            tone="success" if backup == "healthy" else "failure",
        )

    if errors:
        badge(f"{errors} prediction error(s)", "failure" if errors else "success")

    if not s["api_ok"]:
        st.warning("API unreachable — start it with the command in the README.")


def render_predict():
    section(
        "Failure Prediction",
        "Enter a machine reading to get a failure probability and decision.",
    )

    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        machine_type = c1.selectbox("Machine type", ["L", "M", "H"])
        air_temp = c1.number_input(
            "Air temperature [K]", 250.0, 350.0, 300.0, 1.0
        )
        process_temp = c1.number_input(
            "Process temperature [K]", 250.0, 400.0, 310.0, 1.0
        )
        rot_speed = c2.number_input(
            "Rotational speed [rpm]", 0.0, 10000.0, 1500.0, 1.0
        )
        torque = c2.number_input("Torque [Nm]", 0.0, 200.0, 40.0, 1.0)
        tool_wear = c2.number_input("Tool wear [min]", 0.0, 300.0, 10.0, 1.0)
        submitted = st.form_submit_button("Run prediction", use_container_width=True)

    if not submitted:
        return

    payload = {
        "type": machine_type,
        "air_temperature": air_temp,
        "process_temperature": process_temp,
        "rotational_speed": rot_speed,
        "torque": torque,
        "tool_wear": tool_wear,
    }

    try:
        result = predict(payload)
    except ApiError as exc:
        st.error(f"Prediction failed — {exc}")
        return

    prob = float(result.get("probability", 0.0))
    label = result.get("prediction_label", "?")
    is_failure = label == "Failure"
    tone = "failure" if is_failure else "success"

    st.markdown("---")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"### Decision: {label}")
        st.progress(prob)
        st.caption(f"Failure probability: {prob * 100:.2f}%")
    with c2:
        kpi_card("Failure probability", f"{prob * 100:.2f}%", tone=tone)
        kpi_card("Threshold", f"{result.get('threshold', 0):.3f}")
        kpi_card("Model", result.get("model_name", "?"))

    if is_failure:
        st.error("Maintenance recommended — probability exceeds the decision threshold.")
    else:
        st.success("No failure indicated — normal operation.")


def render_metrics():
    section(
        "Serving Metrics",
        "Instant Prometheus counters/gauges from /metrics. Time-series "
        "dashboards live in Grafana (localhost:3000).",
    )

    try:
        m = metrics()
    except ApiError as exc:
        st.error(f"Metrics unavailable: {exc}")
        return

    total_preds = counter_sum(m, "mre_predictions_total")
    errors = counter_sum(m, "mre_prediction_errors_total")
    loaded = gauge_map(m, "mre_model_loaded")
    latency = histogram_stats(m, "mre_prediction_latency_seconds")

    loaded_count = sum(1 for v in loaded.values() if v >= 1)
    avg_lat = (
        round(sum(x["avg"] for x in latency.values()) / len(latency), 4)
        if latency
        else None
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Predictions served", str(total_preds))
    with c2:
        kpi_card("Errors", str(errors), tone="failure" if errors else "success")
    with c3:
        kpi_card(
            "Avg latency",
            f"{avg_lat * 1000:.1f} ms" if avg_lat is not None else "—",
        )
    with c4:
        kpi_card("Models loaded", f"{loaded_count}/{len(loaded) or 2}")

    if total_preds == 0 and not loaded:
        st.info("No serving metrics available yet — submit a prediction first.")
        return

    # Predictions by model and label.
    preds = m.get("mre_predictions_total", [])
    if preds:
        rows = [
            {
                "Model": labels.get("model_name", "?"),
                "Predicted label": labels.get("prediction_label", "?"),
                "Count": int(value),
            }
            for _, labels, value in preds
        ]
        st.markdown("**Predictions by model and label**")
        st.dataframe(rows, width="stretch", hide_index=True)

    # Per-model latency (bar chart from /metrics histogram).
    if latency:
        lat_frame = pd.DataFrame(
            {
                "model": list(latency.keys()),
                "avg_latency_ms": [x["avg"] * 1000 for x in latency.values()],
            }
        ).set_index("model")
        st.markdown("**Average inference latency (ms, per model)**")
        st.bar_chart(lat_frame)

    # Optional Prometheus time-series latency chart.
    try:
        series = prometheus_query_range(
            "rate(mre_prediction_latency_seconds_sum[5m]) / "
            "rate(mre_prediction_latency_seconds_count[5m])",
            minutes=60,
        )
        if series:
            frames = []
            for metric_labels, points in series:
                model = metric_labels.get("model_name", "?")
                df = pd.DataFrame(
                    {
                        "time": pd.to_datetime([p[0] for p in points], unit="s"),
                        "ms": [p[1] * 1000 for p in points],
                        "model": model,
                    }
                )
                frames.append(df)
            if frames:
                wide = pd.concat(frames).pivot(
                    index="time", columns="model", values="ms"
                )
                st.markdown("**Latency over the last hour (ms, from Prometheus)**")
                st.line_chart(wide)
    except ApiError:
        st.caption("Prometheus time-series unavailable; showing instant values only.")


if page == "Overview":
    render_overview()
elif page == "Predict":
    render_predict()
elif page == "Metrics":
    render_metrics()
elif page == "Drift":
    render_drift()
elif page == "Model Registry":
    render_registry()
