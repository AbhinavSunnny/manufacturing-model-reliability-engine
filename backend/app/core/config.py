"""Application configuration, loaded from environment variables and `.env`.

This single Settings object is shared by the FastAPI backend and the ml/
training and registry scripts, so app settings, the MLflow tracking URI and
the model paths all come from one place.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root: backend/app/core/config.py -> parents[3]
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):

    # --- Application ---
    APP_NAME: str = "Manufacturing Model Reliability Engine"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_VERSION: str = "v1"

    # --- MLflow experiment tracking ---
    MLFLOW_TRACKING_URI: str = (
        f"sqlite:///{PROJECT_ROOT / 'ml' / 'tracking' / 'mlflow.db'}"
    )
    MLFLOW_EXPERIMENT_NAME: str = "manufacturing-failure-prediction"

    # --- Model serving ---
    PRIMARY_MODEL_NAME: str = "random_forest"
    BACKUP_MODEL_NAME: str = "xgboost"
    PRIMARY_MODEL_PATH: str = str(
        PROJECT_ROOT / "ml" / "artifacts" / "random_forest.joblib"
    )
    BACKUP_MODEL_PATH: str = str(
        PROJECT_ROOT / "ml" / "artifacts" / "xgboost.joblib"
    )
    THRESHOLDS_PATH: str = str(
        PROJECT_ROOT / "ml" / "evaluation" / "thresholds.json"
    )
    PREDICTION_LOG_PATH: str = str(
        PROJECT_ROOT / "ml" / "prediction_log" / "predictions.db"
    )

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Reusable configuration instance
settings = Settings()
