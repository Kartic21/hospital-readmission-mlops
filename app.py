"""
app.py — Stage 4.1: FastAPI inference service.
Implement GET /health and POST /predict, then demonstrate it from the operations notebook.

Run:  uvicorn app:app --reload
"""
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
THRESHOLD = 0.5

_model = None
_input_columns = None


@asynccontextmanager
async def _lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(title="Hospital Readmission Predictor", version="1.0", lifespan=_lifespan)

_logger = logging.getLogger("predictions")
_logger.setLevel(logging.INFO)
if not _logger.handlers:
    _handler = logging.FileHandler(ARTIFACTS / "predictions.log")
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(_handler)


class PredictRequest(BaseModel):
    features: dict = Field(..., description="Raw encounter features (column -> value)")


class PredictResponse(BaseModel):
    readmission_probability: float
    readmitted_30d: int
    threshold: float


def _load_model():
    global _model, _input_columns
    if _model is None:
        model_path = ARTIFACTS / "best_model.pkl"
        columns_path = ARTIFACTS / "input_columns.json"
        if model_path.exists() and columns_path.exists():
            _model = joblib.load(model_path)
            _input_columns = json.loads(columns_path.read_text())
    return _model, _input_columns


@app.get("/health")
def health():
    model, _ = _load_model()
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if not request.features:
        raise HTTPException(status_code=422, detail="features must be a non-empty object")

    model, input_columns = _load_model()
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    row = {col: request.features.get(col) for col in input_columns}
    X = pd.DataFrame([row], columns=input_columns)

    probability = float(model.predict_proba(X)[0, 1])
    label = int(probability >= THRESHOLD)

    _logger.info(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "readmission_probability": round(probability, 4),
        "readmitted_30d": label,
    }))

    return PredictResponse(readmission_probability=probability, readmitted_30d=label, threshold=THRESHOLD)
