"""Prediction endpoint."""

import logging

from fastapi import APIRouter, HTTPException

from app.schemas import PredictionInput, PredictionResponse
from app.services.model_service import build_features, model_manager


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
async def predict(input_data: PredictionInput):

    try:
        features_df = build_features(input_data)
        probability, prediction, model_name, threshold = model_manager.predict(
            features_df
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return PredictionResponse(
        probability=round(probability, 6),
        prediction=prediction,
        prediction_label="Failure" if prediction == 1 else "Normal",
        model_name=model_name,
        threshold=threshold,
    )
