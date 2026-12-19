"""Model registry & governance section — reuses MLflow + Phase 6 promotion."""

import streamlit as st
from mlflow.tracking import MlflowClient

from ml.common import MODEL_CANDIDATES
from ml.registry.promotion import get_champion_version, get_version_metrics
from ml.tracking.mlflow_config import configure_mlflow
from theme import kpi_card, section


def _connect():
    configure_mlflow()
    return MlflowClient()


def render_registry():
    section(
        "Model Registry & Governance",
        "Champion = the version under the 'production' alias. Challengers "
        "are promoted only through the Phase 6 gate.",
    )

    try:
        client = _connect()
    except Exception as exc:
        st.error(f"Could not connect to MLflow: {exc}")
        return

    info = {}
    for model_name, model_type in MODEL_CANDIDATES.items():
        try:
            champion = get_champion_version(client, model_name)
        except Exception:
            champion = None
        try:
            versions = client.search_model_versions(f"name = '{model_name}'")
            latest = (
                max(versions, key=lambda mv: int(mv.version))
                if versions
                else None
            )
        except Exception:
            latest = None
        info[model_name] = {
            "type": model_type,
            "champion": champion.version if champion else None,
            "latest": latest.version if latest else None,
        }

    # Governance table.
    rows = [
        {
            "Model": model_name,
            "Type": v["type"],
            "Champion (production)": v["champion"],
            "Latest version": v["latest"],
        }
        for model_name, v in info.items()
    ]
    st.dataframe(rows, width="stretch", hide_index=True)

    st.markdown("---")

    # Champion metrics per model.
    for model_name, v in info.items():
        if v["champion"] is None:
            st.caption(f"{model_name}: no champion promoted yet.")
            continue

        try:
            metrics = get_version_metrics(client, model_name, v["champion"])
        except Exception as exc:
            st.warning(
                f"{model_name}: could not read champion metrics ({exc})."
            )
            continue

        st.markdown(f"**{model_name}** · v{v['champion']}")
        cols = st.columns(len(metrics))
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name, round(value, 4))
