"""Prometheus metrics for the serving API.

All metric objects are defined once here (and imported by the prediction
endpoint, the model manager and the tests) so they are registered exactly
once against the prometheus_client default registry. Importing
prometheus_client also registers the default process/GC/platform collectors:
the GC and platform collectors export on every OS, while the process
collector (CPU/memory) only emits on Linux, where it reads /proc.
"""

from prometheus_client import Counter, Gauge, Histogram


PREDICTION_TOTAL = Counter(
    "mre_predictions_total",
    "Predictions served, by model and predicted class.",
    ["model_name", "prediction_label"],
)

PREDICTION_LATENCY = Histogram(
    "mre_prediction_latency_seconds",
    "End-to-end prediction latency in seconds, by model.",
    ["model_name"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

PREDICTION_ERRORS = Counter(
    "mre_prediction_errors_total",
    "Prediction errors, by error type.",
    ["error_type"],
)

MODEL_LOADED = Gauge(
    "mre_model_loaded",
    "1 if the model is currently loaded, 0 otherwise.",
    ["model_name"],
)
