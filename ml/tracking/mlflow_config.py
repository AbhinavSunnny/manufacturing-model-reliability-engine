"""MLflow experiment tracking configuration."""

import mlflow

from backend.app.core.config import settings


def configure_mlflow():

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    print("MLflow configured successfully")
    print("Tracking URI:", settings.MLFLOW_TRACKING_URI)
    print("Experiment:", settings.MLFLOW_EXPERIMENT_NAME)
