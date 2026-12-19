# Project Status

Manufacturing Model Reliability Engine — ML pipeline (sklearn/XGBoost/MLflow) + FastAPI serving for the AI4I 2020 predictive-maintenance dataset.

## Phases

- Phase 0 — Foundations (de48cd6): shared ml module (`ml/common.py`), centralized config (`backend/app/core/config.py`), README, .gitignore.
- Phase 1 — Serving (6830530, bcb226c): `/predict` endpoint, model loading, primary/backup failover, real readiness.
- Phase 2 — Registry + CI (819baf0): registration + promotion (staging/production aliases), validation-gate fix, registry tests, GitHub Actions CI.
- Phase 3 — Test coverage: DONE (3d5af43).
- Phase 4 — Deployment: Dockerfile, docker-compose, curated requirements. DONE (a950893).
- Phase 5 — Production reliability: Prometheus/Grafana, prediction logging, drift detection. DONE.
- Phase 6 — Model governance: champion/challenger promotion, promotion safeguards, rollback. DONE.
- Phase 7 — Scheduled drift-triggered retraining: drift check, lock, cooldown, retrain + champion/challenger promotion. DONE.
- Phase 8 — Streamlit dashboard: prediction UI, serving metrics, drift, model registry; light enterprise theme. DONE.
- Phase 9 — Release & portfolio readiness: CI fix (dev deps), README prerequisites, MIT LICENSE. DONE.

## Architecture

- `backend/` FastAPI service: `/health /live /ready /predict /metrics`; primary/backup model failover in `model_service.py`; Prometheus metrics in `monitoring/metrics.py`; append-only prediction log (SQLite, feature values only, autocommit) in `monitoring/prediction_log.py`.
- `ml/` training pipeline: download -> validate -> split -> preprocess -> train (RF/XGB, MLflow-tracked) -> threshold analysis -> held-out eval -> registry (validate + register/promote).
- `ml/registry/promotion.py`: champion/challenger comparison — a challenger is promoted only if it passes the absolute gates AND is no worse than the "production" champion on every gate metric (and better on one); `rollback_production` re-points "production".
- `ml/drift/detect_drift.py`: PSI feature drift vs `ml/evaluation/reference_stats.json` baseline; min 100 samples; exits 1 on significant drift.
- `ml/drift/retrain_on_drift.py`: scheduled drift check (sample gate + significant PSI) -> fcntl lock + cooldown -> retrain -> Phase 6 champion/challenger promotion; run-once (cron) or `--interval` loop.
- `ml/common.py` single source of truth: FEATURES, TARGET, thresholds, paths, `build_preprocessor()`.
- Docker serving image: `python:3.11-slim` (native linux/arm64), non-root user (uid 10001), liveness HEALTHCHECK on `/live` (readiness stays separate at `/ready`). Models mounted read-only from `./ml/artifacts`; `thresholds.json` baked via `COPY ml/`. Image `mre-api:latest` = 1.11 GB (was 1.89 GB before dropping the unused NVIDIA NCCL/CUDA runtime — xgboost installed CPU-only from a patched copy of the official Linux ARM64 wheel with the single `nvidia-nccl-cu12` Requires-Dist line removed, yielding a clean `pip check`).
- `docker-compose.yml`: `api` (8000), `prometheus` (9090, scrapes `/metrics`), `grafana` (3000, provisioned "MRE Serving Overview" dashboard); read-only artifacts volume + bind-mounted `./ml/prediction_log` (host-readable for drift/training).
- `frontend/streamlit_app/`: Streamlit dashboard (Overview, Predict, Metrics, Drift, Model Registry) — calls the API over HTTP and reuses `ml.drift`/`ml.registry`/MLflow locally; light enterprise theme (cards, KPI tiles, severity-colored PSI chart).

## Dependencies

- `requirements.txt` — 29 pinned serving-runtime packages (fastapi, uvicorn, pydantic, pydantic-settings, starlette, joblib, scikit-learn, xgboost, pandas, numpy, scipy, prometheus-client + hard transitive deps).
- `requirements-dev.txt` — `-r requirements.txt` + 77 pinned dev packages (mlflow, matplotlib, seaborn, ucimlrepo, pytest, gunicorn, streamlit, uvicorn standard extras).

## Tests

80 passing. Run: `python -m pytest backend/tests ml/tests -q`

- `backend/tests/`: health (7), metrics (4), prediction_log (5), predictions (7), readiness (4).
- `ml/tests/`: drift (9), preprocessor (5), registry (14), retrain (7), split_data (5), threshold_analysis (4), validate_data (9).

## Commits (main)

- 59c22c6 baseline snapshot
- de48cd6 refactor(phase-0)
- 6830530 feat(phase-1)
- bcb226c fix(serving)
- 819baf0 feat(phase-2)
- 3d5af43 test: ML pipeline validation and threshold analysis coverage
- a950893 feat(phase-4): Docker deployment foundation
- 11cd3f4 feat(phase-5): monitoring, prediction logging, and drift detection
- 3b27a40 feat(phase-6): champion/challenger promotion with safeguards and rollback
- da891b4 feat(phase-7): scheduled drift-triggered retraining

## Next steps

- None pending — all planned phases complete.
