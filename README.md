# Manufacturing Model Reliability Engine

A production-oriented machine-learning pipeline for predicting machine
failures from sensor telemetry (the UCI "AI4I 2020 Predictive Maintenance"
dataset), built with scikit-learn, XGBoost, MLflow, FastAPI and Streamlit.

## Repository layout

    backend/               FastAPI service (health, readiness, prediction, metrics)
    ml/                    Training, evaluation, registry, drift and retraining pipeline
      common.py            Shared constants, paths and preprocessor (single source of truth)
      data/                Dataset download + raw/processed CSV files
      preprocessing/       Validation, train/test split, feature preprocessing
      training/            Model training (plain + MLflow-tracked)
      evaluation/          Threshold analysis, held-out evaluation, reference statistics
      registry/            MLflow registration, validation, champion/challenger promotion
      drift/               PSI drift detection and drift-triggered retraining
      tracking/            MLflow tracking configuration (SQLite backend)
    frontend/streamlit_app Streamlit dashboard (prediction, metrics, drift, registry)
    infrastructure/        Prometheus / Grafana configuration
    .github/               GitHub Actions CI workflow
    deployment/            (reserved) Deployment artifacts
    docs/                  (reserved) Documentation
    scripts/               (reserved) Utility scripts

## Setup

Serving runtime only:

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

Full development environment (training, MLflow, Streamlit, tests):

    pip install -r requirements-dev.txt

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
    python -m ml.evaluation.reference_stats
    python -m ml.training.train_models
    python -m ml.training.train_with_mlflow
    python -m ml.evaluation.evaluate_selected_models
    python -m ml.registry.validate_models
    python -m ml.registry.register_models
    python -m ml.drift.detect_drift
    python -m ml.drift.retrain_on_drift

The pipeline uses the AI4I 2020 predictive-maintenance dataset
(https://archive.ics.uci.edu/dataset/601) and predicts the binary target
"Machine failure" from machine type and five sensor readings.

Note: the API serves predictions from trained model artifacts under
`ml/artifacts/` (gitignored). Run the pipeline above to generate them before
starting the API, otherwise `/ready` returns 503 until the models exist.

## Backend API

Docker (recommended — also starts Prometheus and Grafana):

    docker compose up -d

Local development:

    uvicorn app.main:app --reload --app-dir backend

Endpoints:

    GET  /         service information
    GET  /health   health check
    GET  /live     liveness probe
    GET  /ready    readiness probe (returns 503 until the models are loaded)
    GET  /metrics  Prometheus metrics
    POST /predict  predict failure probability for a single reading

Example:

    curl -X POST http://localhost:8000/predict \
      -H "Content-Type: application/json" \
      -d '{"type":"M","air_temperature":300,"process_temperature":310,
           "rotational_speed":1500,"torque":40,"tool_wear":10}'

## Streamlit dashboard

    streamlit run frontend/streamlit_app/app.py

Open http://localhost:8501 in a browser. The dashboard provides:

- Overview — API, readiness, model health and prediction summary
- Predict — interactive six-sensor form with probability and decision
- Metrics — serving counters, latency and model availability
- Drift — per-feature PSI against the training baseline
- Model Registry — champion (production) and latest versions, champion metrics

## Monitoring

- Prometheus (http://localhost:9090) scrapes `/metrics`.
- Grafana (http://localhost:3000) ships a provisioned "MRE Serving Overview"
  dashboard. Default login: `admin` / `admin` (override via
  `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD`).
- Drift detection: `python -m ml.drift.detect_drift` (PSI vs reference stats).
- Scheduled retraining: `python -m ml.drift.retrain_on_drift` (run once, or
  `--interval 3600` for a loop); it retrains on significant drift and
  promotes the challenger only through the champion/challenger gate.

## Tests

    python -m pytest backend/tests ml/tests -q

## Configuration

All settings are optional and default to sensible values in
`backend/app/core/config.py`; override them via environment variables or
`.env`:

    APP_NAME, APP_ENV, DEBUG, API_VERSION
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME
    PRIMARY_MODEL_PATH, BACKUP_MODEL_PATH, THRESHOLDS_PATH, PREDICTION_LOG_PATH

## Status

All planned phases are complete: serving, model registry and CI, test
coverage, Docker deployment, monitoring (Prometheus/Grafana, prediction
logging, drift detection), model governance (champion/challenger promotion),
scheduled drift-triggered retraining, and the Streamlit dashboard.
