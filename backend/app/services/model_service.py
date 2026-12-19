"""Model loading and prediction with primary/backup failover."""

import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

# Make the project root importable so the backend can import the shared
# ml package no matter how the app is launched (the backend itself already
# relies on `backend/` being on sys.path for the `app` package).
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.common import FEATURES  # noqa: E402

from app.core.config import settings
from app.monitoring.metrics import MODEL_LOADED


logger = logging.getLogger(__name__)


# API field name -> dataset column name.
INPUT_FIELD_TO_COLUMN = {
    "type": "Type",
    "air_temperature": "Air temperature",
    "process_temperature": "Process temperature",
    "rotational_speed": "Rotational speed",
    "torque": "Torque",
    "tool_wear": "Tool wear",
}


class ModelManager:
    """Loads the primary and backup models and serves predictions.

    The primary model is used by default; if it fails to load it falls back
    to the backup model.
    """

    def __init__(self):
        self.primary = None   # (pipeline, name, threshold)
        self.backup = None
        self.active = None

    def load(self):
        self.primary = self._load_one(
            settings.PRIMARY_MODEL_PATH, settings.PRIMARY_MODEL_NAME
        )
        self.backup = self._load_one(
            settings.BACKUP_MODEL_PATH, settings.BACKUP_MODEL_NAME
        )
        self.active = self.primary if self.primary is not None else self.backup
        MODEL_LOADED.labels(model_name=settings.PRIMARY_MODEL_NAME).set(
            1 if self.primary is not None else 0
        )
        MODEL_LOADED.labels(model_name=settings.BACKUP_MODEL_NAME).set(
            1 if self.backup is not None else 0
        )

    def _load_one(self, path, name):
        try:
            pipeline = joblib.load(path)
            threshold = self._load_threshold(name)
            logger.info(
                "Loaded model %s from %s (threshold=%.3f)",
                name, path, threshold,
            )
            return (pipeline, name, threshold)
        except Exception as exc:
            logger.error("Failed to load model %s from %s: %s", name, path, exc)
            return None

    def _load_threshold(self, name):
        with open(settings.THRESHOLDS_PATH) as file:
            data = json.load(file)
        return float(data[name]["selected_threshold"])

    def predict(self, features_df):
        """Return (probability, prediction, model_name, threshold)."""
        if self.active is None:
            raise RuntimeError("No model is loaded")

        pipeline, name, threshold = self.active

        probability = float(pipeline.predict_proba(features_df)[0][1])
        prediction = int(probability >= threshold)

        return probability, prediction, name, threshold

    def status(self):
        return {
            "primary_model": (
                "healthy" if self.primary is not None else "not_loaded"
            ),
            "backup_model": (
                "healthy" if self.backup is not None else "not_loaded"
            ),
        }


def build_features(input_data):
    """Convert a validated PredictionInput into a model-ready DataFrame."""
    record = {
        INPUT_FIELD_TO_COLUMN[key]: value
        for key, value in input_data.model_dump().items()
    }
    return pd.DataFrame([record], columns=FEATURES)


model_manager = ModelManager()
