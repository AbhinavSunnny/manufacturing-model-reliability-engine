# Project Status

Manufacturing Model Reliability Engine — ML pipeline (sklearn/XGBoost/MLflow) + FastAPI serving for the AI4I 2020 predictive-maintenance dataset.

## Phases

- Phase 0 — Foundations (de48cd6): shared ml module (`ml/common.py`), centralized config (`backend/app/core/config.py`), README, .gitignore.
- Phase 1 — Serving (6830530, bcb226c): `/predict` endpoint, model loading, primary/backup failover, real readiness.
- Phase 2 — Registry + CI (819baf0): registration + promotion (staging/production aliases), validation-gate fix, registry tests, GitHub Actions CI.
- Phase 3 — Test coverage: DONE (3d5af43).
- Phase 4 — Deployment: Dockerfile, docker-compose, curated requirements. DONE.
- Phase 5 — Production reliability: Prometheus/Grafana, prediction logging, drift detection + retraining trigger. Pending.

## Architecture

- `backend/` FastAPI service: `/health /live /ready /predict`; primary/backup model failover in `model_service.py`.
- `ml/` training pipeline: download -> validate -> split -> preprocess -> train (RF/XGB, MLflow-tracked) -> threshold analysis -> held-out eval -> registry (validate + register/promote).
- `ml/common.py` single source of truth: FEATURES, TARGET, thresholds, paths, `build_preprocessor()`.
- Docker serving image: `python:3.11-slim` (native linux/arm64), non-root user (uid 10001), liveness HEALTHCHECK on `/live` (readiness stays separate at `/ready`). Models mounted read-only from `./ml/artifacts`; `thresholds.json` baked via `COPY ml/`. Image `mre-api:latest` = 1.11 GB (was 1.89 GB before dropping the unused NVIDIA NCCL/CUDA runtime — xgboost installed CPU-only from a patched copy of the official Linux ARM64 wheel with the single `nvidia-nccl-cu12` Requires-Dist line removed, yielding a clean `pip check`).
- `docker-compose.yml`: `api` service, port 8000:8000, `APP_ENV=production`, read-only artifacts volume, `restart: unless-stopped`.

## Dependencies

- `requirements.txt` — 28 pinned serving-runtime packages (fastapi, uvicorn, pydantic, pydantic-settings, starlette, joblib, scikit-learn, xgboost, pandas, numpy, scipy + hard transitive deps).
- `requirements-dev.txt` — `-r requirements.txt` + 76 pinned dev packages (mlflow, matplotlib, seaborn, ucimlrepo, pytest, gunicorn, uvicorn standard extras).

## Tests

48 passing. Run: `python -m pytest backend/tests ml/tests -q`

- `backend/tests/`: health (7), predictions (8), readiness.
- `ml/tests/`: registry (8), validate_data (9), split_data (5), preprocessor (5), threshold_analysis (4).

## Commits (main)

- 59c22c6 baseline snapshot
- de48cd6 refactor(phase-0)
- 6830530 feat(phase-1)
- bcb226c fix(serving)
- 819baf0 feat(phase-2)
- 3d5af43 test: ML pipeline validation and threshold analysis coverage

## Next steps

- Phase 5: Prometheus /metrics, Grafana dashboards, prediction logging, drift detection, retraining trigger.
