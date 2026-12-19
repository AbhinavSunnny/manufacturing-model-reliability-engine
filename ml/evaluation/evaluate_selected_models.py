"""Evaluate the selected models on the held-out test set at the chosen
decision thresholds.

Run:
    python -m ml.evaluation.evaluate_selected_models
"""

import json

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.common import (
    ARTIFACT_DIR,
    EVALUATION_DIR,
    FEATURES,
    TARGET,
    TEST_PATH,
)


THRESHOLD_PATH = EVALUATION_DIR / "thresholds.json"
OUTPUT_PATH = EVALUATION_DIR / "selected_model_test_results.json"


def evaluate_selected_models():

    print("\n========== FINAL THRESHOLD EVALUATION ==========\n")

    test_df = pd.read_csv(TEST_PATH)
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    with open(THRESHOLD_PATH) as file:
        threshold_data = json.load(file)

    results = {}

    for model_name, threshold_info in threshold_data.items():

        model_path = ARTIFACT_DIR / f"{model_name}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        model = joblib.load(model_path)

        threshold = threshold_info["selected_threshold"]

        probabilities = model.predict_proba(X_test)[:, 1]

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)

        specificity = tn / (tn + fp) if (tn + fp) else 0

        metrics = {
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1_score": float(
                f1_score(y_test, predictions, zero_division=0)
            ),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "pr_auc": float(
                average_precision_score(y_test, probabilities)
            ),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        }

        results[model_name] = metrics

        print(f"\n========== {model_name.upper()} ==========")

        for key, value in metrics.items():
            print(f"{key}: {value}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w") as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation saved to:", OUTPUT_PATH)
    print("\nHELD-OUT TEST EVALUATION COMPLETED")


if __name__ == "__main__":
    evaluate_selected_models()
