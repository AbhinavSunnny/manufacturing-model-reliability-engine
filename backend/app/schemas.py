"""Pydantic request/response schemas for the prediction API."""

from typing import Literal

from pydantic import BaseModel, Field


class PredictionInput(BaseModel):
    """A single reading from the manufacturing sensors.

    Numeric bounds mirror `ml.common.FEATURE_BOUNDS` (also enforced by the
    data-validation step).
    """

    type: Literal["L", "M", "H"] = Field(
        ..., description="Machine type: L (low), M (medium), H (high)"
    )
    air_temperature: float = Field(..., ge=250, le=350)
    process_temperature: float = Field(..., ge=250, le=400)
    rotational_speed: float = Field(..., ge=0, le=10000)
    torque: float = Field(..., ge=0, le=200)
    tool_wear: float = Field(..., ge=0, le=300)


class PredictionResponse(BaseModel):
    """Failure probability and the thresholded decision."""

    probability: float
    prediction: int
    prediction_label: str
    model_name: str
    threshold: float
