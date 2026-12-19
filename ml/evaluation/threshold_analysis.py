"""Cross-validated decision-threshold analysis.

Run:
    python -m ml.evaluation.threshold_analysis
"""

import json

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from ml.common import (
    EVALUATION_DIR,
    FEATURES,
    RANDOM_STATE,
    TARGET,
    THRESHOLD_CANDIDATES,
    TRAIN_PATH,
    build_preprocessor,
)


OUTPUT_PATH = EVALUATION_DIR / "thresholds.json"


def build_pipeline(classifier):

    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])


def select_best_threshold(threshold_results):
    """Choose a decision threshold by the business guardrail.

    Prioritize recall while requiring at least 50% precision (a
    failure-prediction model must not raise too many false alarms). When no
    candidate meets the precision bar, fall back to the best F1 score.

    `threshold_results` is a list of dicts with keys "threshold",
    "precision", "recall" and "f1_score". Returns the chosen dict.
    """

    eligible = [
        item for item in threshold_results
        if item["precision"] >= 0.50
    ]

    if eligible:
        return max(
            eligible,
            key=lambda item: (item["recall"], item["f1_score"]),
        )

    return max(
        threshold_results,
        key=lambda item: item["f1_score"],
    )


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

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = {}

    for name, classifier in models.items():

        print(f"\nAnalyzing {name}...")

        pipeline = build_pipeline(classifier)

        # Out-of-fold probabilities: each training row is predicted by a
        # model that did not train on that row.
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

        for threshold in THRESHOLD_CANDIDATES:

            predictions = (probabilities >= threshold).astype(int)

            precision = precision_score(y, predictions, zero_division=0)
            recall = recall_score(y, predictions, zero_division=0)
            f1 = f1_score(y, predictions, zero_division=0)

            threshold_results.append({
                "threshold": threshold,
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1_score": round(float(f1), 4),
            })

        best = select_best_threshold(threshold_results)

        results[name] = {
            "selected_threshold": best["threshold"],
            "selection_metrics": best,
            "all_thresholds": threshold_results,
        }

        print("\nSelected threshold:", best["threshold"])
        print("Precision:", best["precision"])
        print("Recall:", best["recall"])
        print("F1-score:", best["f1_score"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w") as file:
        json.dump(results, file, indent=4)

    print("\nThreshold analysis saved:", OUTPUT_PATH)


if __name__ == "__main__":
    analyze_thresholds()
