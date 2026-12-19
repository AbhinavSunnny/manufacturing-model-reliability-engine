"""Drift-triggered retraining orchestrator.

Checks the prediction log for significant feature drift, and when detected,
retrains both models, registers the new versions, and promotes each challenger
through the Phase 6 champion/challenger gate. A lock file prevents overlapping
runs; a cooldown prevents duplicate retraining.

Run once (cron-friendly):
    python -m ml.drift.retrain_on_drift

Or loop every N seconds:
    python -m ml.drift.retrain_on_drift --interval 3600
"""

import argparse
import fcntl
import json
import os
import time

from mlflow.tracking import MlflowClient

from backend.app.core.config import settings
from ml.common import EVALUATION_DIR, MODEL_CANDIDATES
from ml.drift.detect_drift import (
    MIN_SAMPLES,
    SIGNIFICANT,
    drift_report,
    load_predictions,
)
from ml.registry import promotion, register_models
from ml.tracking.mlflow_config import configure_mlflow
from ml.training import train_with_mlflow


COOLDOWN_HOURS = 24.0


def should_retrain(n_samples, max_psi, min_samples=MIN_SAMPLES,
                   threshold=SIGNIFICANT):
    """True when there are enough samples and the drift is significant."""
    return n_samples >= min_samples and max_psi >= threshold


class Lock:
    """Exclusive, non-blocking file lock (stdlib fcntl)."""

    def __init__(self, path):
        self.path = path
        self._fd = None

    def acquire(self):
        self._fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            os.close(self._fd)
            self._fd = None
            return False

    def release(self):
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None


def recently_retrained(client, model_type, cooldown_hours=COOLDOWN_HOURS,
                       experiment_name=None):
    """True if a FINISHED run for model_type exists within cooldown_hours."""
    try:
        run = register_models.find_latest_finished_run(
            client, model_type, experiment_name
        )
    except RuntimeError:
        return False

    cutoff_ms = (time.time() - cooldown_hours * 3600.0) * 1000.0
    return float(run.info.start_time) >= cutoff_ms


def retrain_and_evaluate(client, experiment_name=None):
    """Retrain both models, register them, and run champion/challenger."""
    train_with_mlflow.train_with_tracking()

    decisions = []
    for model_name, model_type in MODEL_CANDIDATES.items():
        run = register_models.find_latest_finished_run(
            client, model_type, experiment_name
        )
        version, _ = register_models.register_model(
            client, model_name, run.info.run_id
        )
        decision = promotion.evaluate_challenger(
            client, model_name, version.version
        )
        decisions.append(decision)

    return decisions


def check_and_retrain(log_path, reference_stats_path, lock_path,
                      experiment_name=None, limit=1000,
                      min_samples=MIN_SAMPLES,
                      cooldown_hours=COOLDOWN_HOURS):
    """Run one drift check and retrain if significant drift is detected."""
    if not os.path.exists(log_path):
        print("No prediction log found yet.")
        return {"status": "no_data"}

    with open(reference_stats_path) as f:
        reference_stats = json.load(f)

    df = load_predictions(log_path, limit)
    if df.empty:
        print("No predictions logged yet.")
        return {"status": "no_data"}

    report = drift_report(df, reference_stats)
    max_psi = max(report.values())

    if not should_retrain(len(df), max_psi, min_samples, SIGNIFICANT):
        print(f"Max PSI={max_psi:.4f} (n={len(df)}); no retraining needed.")
        return {"status": "no_drift", "max_psi": max_psi, "n": len(df)}

    print(f"Significant drift (max PSI={max_psi:.4f}); attempting retraining.")

    lock = Lock(lock_path)
    if not lock.acquire():
        print("Another retraining run is in progress; skipping.")
        return {"status": "locked"}

    try:
        configure_mlflow()
        client = MlflowClient()

        for model_type in MODEL_CANDIDATES.values():
            if recently_retrained(
                client, model_type, cooldown_hours, experiment_name
            ):
                print(f"Recently retrained {model_type}; skipping.")
                return {"status": "cooldown"}

        decisions = retrain_and_evaluate(client, experiment_name)
        return {
            "status": "retrained",
            "max_psi": max_psi,
            "decisions": decisions,
        }
    finally:
        lock.release()


def main():
    parser = argparse.ArgumentParser(
        description="Scheduled drift-triggered retraining."
    )
    parser.add_argument("--log-path", default=settings.PREDICTION_LOG_PATH)
    parser.add_argument(
        "--reference-stats",
        default=str(EVALUATION_DIR / "reference_stats.json"),
    )
    parser.add_argument(
        "--lock-path",
        default=str(settings.PREDICTION_LOG_PATH + ".lock"),
    )
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    parser.add_argument("--cooldown-hours", type=float, default=COOLDOWN_HOURS)
    parser.add_argument(
        "--interval", type=float, default=0,
        help="Loop every N seconds; 0 (default) runs once.",
    )
    args = parser.parse_args()

    while True:
        result = check_and_retrain(
            args.log_path,
            args.reference_stats,
            args.lock_path,
            limit=args.limit,
            min_samples=args.min_samples,
            cooldown_hours=args.cooldown_hours,
        )
        print("Result:", result)

        if args.interval <= 0:
            break

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
