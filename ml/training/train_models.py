"""Train Random Forest and XGBoost models, evaluate, and save artifacts.

Run:
    python -m ml.training.train_models
"""

import json

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from ml.common import (
    ARTIFACT_DIR,
    EVALUATION_DIR,
    FEATURES,
    RANDOM_STATE,
    TARGET,
    TRAIN_PATH,
    TEST_PATH,
    build_preprocessor,
)


def build_models(scale_pos_weight):

    random_forest = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    xgboost = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return {
        "random_forest": random_forest,
        "xgboost": xgboost,
    }


def evaluate_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(
            average_precision_score(y_test, probabilities)
        ),
    }

    print(f"\n========== {name.upper()} RESULTS ==========")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Normal", "Failure"],
            zero_division=0,
        )
    )

    return metrics


def train_models():

    print("\n========== MODEL TRAINING ==========\n")

    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError("Training or testing dataset is missing.")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    class_counts = y_train.value_counts()

    if 0 not in class_counts or 1 not in class_counts:
        raise ValueError("Training data must contain both target classes.")

    scale_pos_weight = class_counts[0] / class_counts[1]

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Training failure records: {class_counts[1]}")
    print(f"XGBoost scale_pos_weight: {scale_pos_weight:.2f}")

    models = build_models(scale_pos_weight)

    all_metrics = {}

    for name, estimator in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(name, pipeline, X_test, y_test)

        model_path = ARTIFACT_DIR / f"{name}.joblib"
        joblib.dump(pipeline, model_path)

        print(f"\nSaved model: {model_path}")

        all_metrics[name] = metrics

    results_path = EVALUATION_DIR / "model_comparison.json"

    with open(results_path, "w") as file:
        json.dump(all_metrics, file, indent=4)

    print("\n========== TRAINING COMPLETED ==========")
    print(f"Evaluation results saved to: {results_path}")


if __name__ == "__main__":
    train_models()
