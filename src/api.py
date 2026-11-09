"""FastAPI service that serves the trained house price model.

Run locally from the repository root:
    uvicorn src.api:app --reload
Interactive documentation is then available at http://127.0.0.1:8000/docs
"""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.config import CATEGORICAL_FEATURES, MODEL_PATH, NUMERIC_FEATURES, ROOT

logger = logging.getLogger("house_price_api")

DEFAULT_PREDICTION_LOG = ROOT / "logs" / "predictions.jsonl"


class HouseFeatures(BaseModel):
    """Input: one census block group, same columns as the training data."""

    longitude: float = Field(..., ge=-125.0, le=-114.0, description="Longitude")
    latitude: float = Field(..., ge=32.0, le=42.5, description="Latitude")
    housing_median_age: float = Field(..., ge=0, le=100, description="Median building age in years")
    total_rooms: float = Field(..., gt=0, description="Total number of rooms in the block group")
    total_bedrooms: Optional[float] = Field(
        None, ge=0, description="Total number of bedrooms (optional, imputed if missing)"
    )
    population: float = Field(..., ge=0, description="Population of the block group")
    households: float = Field(..., gt=0, description="Number of households")
    median_income: float = Field(
        ..., gt=0, le=20, description="Median income in tens of thousands of USD"
    )
    ocean_proximity: Literal["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "longitude": -122.23,
                    "latitude": 37.88,
                    "housing_median_age": 41,
                    "total_rooms": 880,
                    "total_bedrooms": 129,
                    "population": 322,
                    "households": 126,
                    "median_income": 8.3252,
                    "ocean_proximity": "NEAR BAY",
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    predicted_median_house_value: float
    model: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup."""
    path = Path(os.getenv("MODEL_PATH", str(MODEL_PATH)))
    app.state.model = None
    app.state.model_name = None
    if path.exists():
        app.state.model = joblib.load(path)
        app.state.model_name = type(app.state.model.named_steps["model"]).__name__
        logger.info("Loaded model %s from %s", app.state.model_name, path)
    else:
        logger.warning("Model file not found at %s - run 'python -m src.train' first", path)
    yield


app = FastAPI(
    title="House Price Prediction API",
    description="Predicts the median house value of a California census block group.",
    version="1.0.0",
    lifespan=lifespan,
)


def _log_prediction(features: dict, prediction: float, latency_ms: float, model_name: str):
    """Append one JSON line per prediction (used later for monitoring).

    A logging problem must never break a prediction, so errors are only reported.
    """
    path = Path(os.getenv("PREDICTION_LOG_PATH", str(DEFAULT_PREDICTION_LOG)))
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "prediction": prediction,
        "latency_ms": round(latency_ms, 2),
        "features": features,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Could not write prediction log: %s", exc)


@app.get("/health")
def health(request: Request):
    """Liveness/readiness check: returns 503 if the model is not loaded."""
    if request.app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model": request.app.state.model_name}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures, request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    raw = features.model_dump()
    row = dict(raw)
    if row["total_bedrooms"] is None:
        row["total_bedrooms"] = np.nan  # the pipeline imputes the median
    X = pd.DataFrame([row], columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    start = time.perf_counter()
    prediction = float(model.predict(X)[0])
    latency_ms = (time.perf_counter() - start) * 1000

    _log_prediction(raw, prediction, latency_ms, request.app.state.model_name)
    return PredictionResponse(
        predicted_median_house_value=round(prediction, 2),
        model=request.app.state.model_name,
    )
