# Manufacturing Model Reliability Engine

A production-oriented machine-learning pipeline for predicting machine
failures from sensor telemetry (the UCI "AI4I 2020 Predictive Maintenance"
dataset), built with scikit-learn, XGBoost, MLflow and FastAPI.

## Repository layout

    backend/               FastAPI service (health, readiness)
    ml/                    Training and evaluation pipeline
      common.py            Shared constants, paths and preprocessor (single source of truth)
      data/                Dataset download + raw/processed CSV files
      preprocessing/       Validation, train/test split, feature preprocessing
      training/            Model training (plain + MLflow-tracked)
      evaluation/          Threshold analysis and held-out evaluation
      registry/            MLflow model registration and validation
      tracking/            MLflow tracking configuration (SQLite backend)
    infrastructure/        (reserved) Docker / Kubernetes / Prometheus / Grafana
    deployment/            (reserved) GitHub Actions workflows
    frontend/              (reserved) Streamlit app
    docs/                  (reserved) Documentation
    scripts/               (reserved) Utility scripts

## Setup

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

Copy `.env.example` to `.env` if you want to override the defaults. All
settings (application, MLflow, model paths) live in
`backend/app/core/config.py`.

## ML pipeline

Run every script from the project root with `python -m`:

    python -m ml.data.download_dataset
    python -m ml.preprocessing.validate_data
    python -m ml.preprocessing.split_data
    python -m ml.preprocessing.preprocessor
    python -m ml.evaluation.threshold_analysis
    python -m ml.training.train_models
    python -m ml.training.train_with_mlflow
    python -m ml.evaluation.evaluate_selected_models
    python -m ml.registry.validate_models

The pipeline uses the AI4I 2020 predictive-maintenance dataset
(https://archive.ics.uci.edu/dataset/601) and predicts the binary target
"Machine failure" from machine type and five sensor readings.

## Backend API

    cd backend
    uvicorn app.main:app --reload

Endpoints:

    GET  /         service information
    GET  /health   health check
    GET  /live     liveness probe
    GET  /ready    readiness probe (returns 503 until dependencies are ready)

## Tests

    python -m pytest backend/tests -q

## Configuration

All settings are optional and default to sensible values in
`backend/app/core/config.py`; override them via environment variables or
`.env`:

    APP_NAME, APP_ENV, DEBUG, API_VERSION
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME
    PRIMARY_MODEL_PATH, BACKUP_MODEL_PATH, THRESHOLDS_PATH

## Status

This project is under active development. The remaining production-grade
work (CI/CD, containerization, monitoring, drift detection) is tracked in
the implementation roadmap.
