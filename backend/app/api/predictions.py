"""Prediction endpoint."""

import logging
import time

from fastapi import APIRouter, HTTPException

from app.monitoring.metrics import (
    PREDICTION_ERRORS,
    PREDICTION_LATENCY,
    PREDICTION_TOTAL,
)
from app.monitoring.prediction_log import prediction_logger
from app.schemas import PredictionInput, PredictionResponse
from app.services.model_service import build_features, model_manager


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict(input_data: PredictionInput):
    start = time.perf_counter()

    try:
        features_df = build_features(input_data)
        probability, prediction, model_name, threshold = model_manager.predict(
            features_df
        )
    except RuntimeError as exc:
        PREDICTION_ERRORS.labels(error_type="no_model_loaded").inc()
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        PREDICTION_ERRORS.labels(error_type="internal_error").inc()
        raise

    prediction_label = "Failure" if prediction == 1 else "Normal"

    PREDICTION_TOTAL.labels(
        model_name=model_name, prediction_label=prediction_label
    ).inc()
    PREDICTION_LATENCY.labels(model_name=model_name).observe(
        time.perf_counter() - start
    )

    try:
        prediction_logger.log(input_data)
    except Exception:
        # Logging is best-effort: a failed write must never fail a prediction.
        logger.exception("Failed to write prediction log")

    return PredictionResponse(
        probability=round(probability, 6),
        prediction=prediction,
        prediction_label=prediction_label,
        model_name=model_name,
        threshold=threshold,
    )
