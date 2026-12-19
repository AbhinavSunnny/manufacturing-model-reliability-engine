
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier

from ml.tracking.mlflow_config import configure_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "ml" / "artifacts"
EVALUATION_DIR = PROJECT_ROOT / "ml" / "evaluation"

THRESHOLD_PATH = EVALUATION_DIR / "thresholds.json"

TARGET = "Machine failure"

CATEGORICAL = ["Type"]

NUMERIC = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

FEATURES = CATEGORICAL + NUMERIC

RANDOM_STATE = 42


def build_preprocessor():

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL,
            ),
            ("numeric", "passthrough", NUMERIC),
        ]
    )


def build_models(scale_pos_weight):

    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_with_tracking():

    configure_mlflow()

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    counts = y_train.value_counts()

    scale_pos_weight = counts[0] / counts[1]

    with open(THRESHOLD_PATH) as file:
        threshold_data = json.load(file)

    models = build_models(scale_pos_weight)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    for name, estimator in models.items():

        threshold = threshold_data[name]["selected_threshold"]

        with mlflow.start_run(run_name=name) as run:

            print(f"\nTraining and tracking: {name}")

            pipeline = Pipeline([
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ])

            pipeline.fit(X_train, y_train)

            probabilities = pipeline.predict_proba(X_test)[:, 1]

            predictions = (
                probabilities >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1],
            ).ravel()

            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "f1_score": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "roc_auc": roc_auc_score(
                    y_test, probabilities
                ),
                "pr_auc": average_precision_score(
                    y_test, probabilities
                ),
                "true_positives": int(tp),
                "false_positives": int(fp),
                "true_negatives": int(tn),
                "false_negatives": int(fn),
            }

            params = estimator.get_params()

            mlflow.log_params({
                "model_name": name,
                "random_state": RANDOM_STATE,
                "training_records": len(X_train),
                "testing_records": len(X_test),
                "failure_weight": round(scale_pos_weight, 4),
                "decision_threshold": threshold,
            })

            mlflow.log_params({
                f"model_{key}": value
                for key, value in params.items()
                if isinstance(value, (str, int, float, bool))
                or value is None
            })

            mlflow.log_metrics({
                key: float(value)
                for key, value in metrics.items()
            })

            model_path = ARTIFACT_DIR / f"{name}_mlflow.joblib"

            joblib.dump(pipeline, model_path)

            mlflow.log_artifact(
                str(model_path),
                artifact_path="model_files",
            )
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                input_example=X_train.head(3),
                serialization_format="cloudpickle",
            )

            mlflow.set_tags({
                "project": "Manufacturing Model Reliability Engine",
                "dataset": "AI4I 2020",
                "model_role": (
                    "primary_candidate"
                    if name == "random_forest"
                    else "backup_candidate"
                ),
            })

            print("Metrics:", metrics)
            print("Run ID:", run.info.run_id)

    print("\nMLFLOW TRAINING COMPLETED")


if __name__ == "__main__":
    train_with_tracking()
