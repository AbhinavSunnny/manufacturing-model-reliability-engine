
import json
from pathlib import Path

import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "ml/data/processed/train.csv"
OUTPUT_PATH = PROJECT_ROOT / "ml/evaluation/thresholds.json"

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

THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
              0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
              0.70, 0.75, 0.80, 0.85, 0.90]


def build_pipeline(classifier):

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL,
            ),
            ("numeric", "passthrough", NUMERIC),
        ]
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def analyze_thresholds():

    print("\n========== THRESHOLD ANALYSIS ==========\n")

    df = pd.read_csv(TRAIN_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    counts = y.value_counts()

    scale_pos_weight = counts[0] / counts[1]

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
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
            random_state=42,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = {}

    for name, classifier in models.items():

        print(f"\nAnalyzing {name}...")

        pipeline = build_pipeline(classifier)

        # Generate out-of-fold probabilities:
        # each training row is predicted by a model
        # that did not train on that row.
        probabilities = cross_val_predict(
            pipeline,
            X,
            y,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]

        print(
            "Cross-validation PR-AUC:",
            round(average_precision_score(y, probabilities), 4),
        )

        threshold_results = []

        for threshold in THRESHOLDS:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            precision = precision_score(
                y, predictions, zero_division=0
            )

            recall = recall_score(
                y, predictions, zero_division=0
            )

            f1 = f1_score(
                y, predictions, zero_division=0
            )

            threshold_results.append({
                "threshold": threshold,
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1_score": round(float(f1), 4),
            })

        # Initial business guardrail:
        # prioritize recall while requiring at least
        # 50% precision. This is a configurable assumption.
        eligible = [
            item for item in threshold_results
            if item["precision"] >= 0.50
        ]

        if eligible:
            best = max(
                eligible,
                key=lambda item: (
                    item["recall"],
                    item["f1_score"],
                ),
            )
        else:
            best = max(
                threshold_results,
                key=lambda item: item["f1_score"],
            )

        results[name] = {
            "selected_threshold": best["threshold"],
            "selection_metrics": best,
            "all_thresholds": threshold_results,
        }

        print("\nSelected threshold:", best["threshold"])
        print("Precision:", best["precision"])
        print("Recall:", best["recall"])
        print("F1-score:", best["f1_score"])

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(OUTPUT_PATH, "w") as file:
        json.dump(results, file, indent=4)

    print("\nThreshold analysis saved:", OUTPUT_PATH)


if __name__ == "__main__":
    analyze_thresholds()
