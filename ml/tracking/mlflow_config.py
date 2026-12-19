
from pathlib import Path

import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRACKING_DIR = PROJECT_ROOT / "ml" / "tracking"
TRACKING_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = TRACKING_DIR / "mlflow.db"

TRACKING_URI = f"sqlite:///{DATABASE_PATH}"

EXPERIMENT_NAME = "manufacturing-failure-prediction"


def configure_mlflow():

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    print("MLflow configured successfully")
    print("Tracking URI:", TRACKING_URI)
    print("Experiment:", EXPERIMENT_NAME)
