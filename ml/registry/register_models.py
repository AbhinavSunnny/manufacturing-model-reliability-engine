
import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd

from mlflow.tracking import MlflowClient

from ml.tracking.mlflow_config import configure_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_DATA_PATH = (
    PROJECT_ROOT / "ml" / "data" / "processed" / "train.csv"
)

REPORT_PATH = (
    PROJECT_ROOT / "ml" / "evaluation" / "model_validation.json"
)

TARGET = "Machine failure"

FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

MODEL_CANDIDATES = {
    "manufacturing-failure-primary": "random_forest",
    "manufacturing-failure-backup": "xgboost",
}

# Initial project acceptance criteria.
# These are engineering thresholds, not certified plant safety limits.
VALIDATION_THRESHOLDS = {
    "recall": 0.80,
    "precision": 0.45,
    "pr_auc": 0.75,
    "f1_score": 0.60,
}


def validate_metrics(metrics):

    checks = {}

    for metric_name, minimum in VALIDATION_THRESHOLDS.items():

        actual = metrics.get(metric_name)

        checks[metric_name] = {
            "actual": actual,
            "required": minimum,
            "passed": (
                actual is not None
                and actual >= minimum
            ),
        }

    return checks


def validate_registered_model(
    client,
    model_name,
    expected_model_type,
    sample_data,
):

    print(f"\nValidating: {model_name}")

    versions = client.search_model_versions(
        filter_string=f"name = '{model_name}'"
    )

    if not versions:
        raise RuntimeError(
            f"No registered versions found for {model_name}"
        )

    latest_version = max(
        versions,
        key=lambda item: int(item.version),
    )

    version_number = latest_version.version
    run_id = latest_version.run_id

    if not run_id:
        raise RuntimeError(
            f"No source run associated with {model_name}"
        )

    run = client.get_run(run_id)

    actual_model_type = run.data.tags.get("model_name")

    if actual_model_type != expected_model_type:
        raise RuntimeError(
            f"Unexpected model type for {model_name}: "
            f"{actual_model_type}"
        )

    # Read metrics already recorded in the successful MLflow run.
    # This does not reevaluate the held-out test dataset.
    metrics = run.data.metrics

    metric_checks = validate_metrics(metrics)

    # Load the registered model and perform an inference smoke test.
    model_uri = (
        f"models:/{model_name}/{version_number}"
    )

    model = mlflow.pyfunc.load_model(model_uri)

    prediction = model.predict(sample_data)

    if len(prediction) != len(sample_data):
        raise RuntimeError(
            "Prediction output length does not match input length."
        )

    artifact_check = {
        "loaded": True,
        "prediction_test_passed": True,
        "sample_records": len(sample_data),
    }

    all_metrics_passed = all(
        check["passed"]
        for check in metric_checks.values()
    )

    validation_passed = (
        all_metrics_passed
        and artifact_check["loaded"]
        and artifact_check["prediction_test_passed"]
    )

    result = {
        "model_name": model_name,
        "model_type": expected_model_type,
        "version": version_number,
        "source_run_id": run_id,
        "validation_status": (
            "passed" if validation_passed else "failed"
        ),
        "metrics": {
            name: metrics.get(name)
            for name in VALIDATION_THRESHOLDS
        },
        "metric_checks": metric_checks,
        "artifact_check": artifact_check,
        "validated_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    client.set_model_version_tag(
        model_name,
        version_number,
        "validation_status",
        result["validation_status"],
    )

    client.set_model_version_tag(
        model_name,
        version_number,
        "validation_policy",
        "manufacturing-reliability-v1",
    )

    print("Version:", version_number)
    print("Validation:", result["validation_status"])
    print("Metric checks:")

    for name, check in metric_checks.items():
        print(
            f"  {name}: {check['actual']} "
            f"(minimum: {check['required']}) "
            f"=> {'PASS' if check['passed'] else 'FAIL'}"
        )

    print("Artifact loading:", artifact_check["loaded"])
    print("Prediction smoke test:", artifact_check["prediction_test_passed"])

    return result


def main():

    configure_mlflow()

    client = MlflowClient()

    if not TRAIN_DATA_PATH.exists():
        raise FileNotFoundError(TRAIN_DATA_PATH)

    train_df = pd.read_csv(TRAIN_DATA_PATH)

    sample_data = train_df[FEATURES].head(5).copy()

    if len(sample_data) != 5:
        raise ValueError("Insufficient sample records.")

    results = []

    for model_name, expected_type in MODEL_CANDIDATES.items():

        result = validate_registered_model(
            client=client,
            model_name=model_name,
            expected_model_type=expected_type,
            sample_data=sample_data,
        )

        results.append(result)

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(REPORT_PATH, "w") as file:
        json.dump(
            {
                "validation_policy": "manufacturing-reliability-v1",
                "results": results,
            },
            file,
            indent=4,
        )

    print("\nMODEL VALIDATION SUMMARY")

    for result in results:
        print(
            f"{result['model_name']}: "
            f"{result['validation_status'].upper()}"
        )

    print("\nValidation report saved to:")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
