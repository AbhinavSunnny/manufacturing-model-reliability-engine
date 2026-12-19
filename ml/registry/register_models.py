"""Register trained models in MLflow and assign model-version aliases.

Flow per candidate model (see ml.common.MODEL_CANDIDATES):
  1. Find the latest FINISHED run for the model type (params.model_name).
  2. Register it (idempotent: skipped if that run is already registered).
  3. Validate the registered version against the acceptance gates.
  4. Assign the "staging" alias, then "production" if validation passed.

Run:
    python -m ml.registry.register_models
"""

import json
from datetime import datetime, timezone

import mlflow
import pandas as pd

from mlflow.tracking import MlflowClient

from backend.app.core.config import settings

from ml.common import (
    EVALUATION_DIR,
    FEATURES,
    MODEL_CANDIDATES,
    TRAIN_PATH,
)
from ml.registry.validate_models import validate_registered_model
from ml.tracking.mlflow_config import configure_mlflow


REPORT_PATH = EVALUATION_DIR / "model_registration.json"


def find_latest_finished_run(client, model_type, experiment_name=None):

    name = (
        experiment_name
        if experiment_name is not None
        else settings.MLFLOW_EXPERIMENT_NAME
    )

    experiment = client.get_experiment_by_name(name)

    if experiment is None:
        raise RuntimeError(f"Experiment not found: {name}")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"params.model_name = '{model_type}' "
            f"and attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.start_time DESC"],
    )

    if not runs:
        raise RuntimeError(
            f"No finished run found for model_type={model_type}"
        )

    return runs[0]


def find_registered_version(client, model_name, run_id):

    versions = client.search_model_versions(
        filter_string=f"name = '{model_name}' and run_id = '{run_id}'"
    )

    return versions[0] if versions else None


def register_model(client, model_name, run_id):
    """Register a run's model, skipping if it is already registered."""

    existing = find_registered_version(client, model_name, run_id)

    if existing is not None:
        return existing, False

    version = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=model_name,
    )

    return version, True


def set_model_alias(client, model_name, version, alias):

    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=str(version),
    )


def register_and_promote(client, sample_data, experiment_name=None):

    results = []

    for model_name, model_type in MODEL_CANDIDATES.items():

        run = find_latest_finished_run(client, model_type, experiment_name)
        run_id = run.info.run_id

        _, created = register_model(client, model_name, run_id)

        validation = validate_registered_model(
            client=client,
            model_name=model_name,
            expected_model_type=model_type,
            sample_data=sample_data,
        )

        version = validation["version"]

        set_model_alias(client, model_name, version, "staging")

        promoted = False
        if validation["validation_status"] == "passed":
            set_model_alias(client, model_name, version, "production")
            promoted = True

        results.append({
            "model_name": model_name,
            "model_type": model_type,
            "version": version,
            "registered": created,
            "validation_status": validation["validation_status"],
            "alias": "production" if promoted else "staging",
            "source_run_id": run_id,
        })

    return results


def main():

    configure_mlflow()

    client = MlflowClient()

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    train_df = pd.read_csv(TRAIN_PATH)

    sample_data = train_df[FEATURES].head(5).copy()

    results = register_and_promote(client, sample_data)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w") as file:
        json.dump(
            {
                "promotion_policy": "manufacturing-reliability-v1",
                "registered_at": datetime.now(timezone.utc).isoformat(),
                "results": results,
            },
            file,
            indent=4,
        )

    print("\nMODEL REGISTRATION SUMMARY")

    for result in results:
        print(
            f"{result['model_name']} v{result['version']}: "
            f"{result['validation_status'].upper()} "
            f"-> alias '{result['alias']}'"
        )

    print("\nRegistration report saved to:")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
