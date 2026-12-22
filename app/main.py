import os
from pathlib import Path

import joblib

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.security.auth import verify_api_key


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_VERSION = os.getenv("MODEL_VERSION", "v2")

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "registry"
    / MODEL_VERSION
    / "intent_classifier.joblib"
)


# Load the approved model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Approved model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# Initialise FastAPI
app = FastAPI(
    title="Customer Support Intent Classification API",
    description="Authenticated customer support intent prediction.",
    version="1.0.0",
)


# Request schema
class PredictionRequest(BaseModel):
    message: str = Field(
        min_length=3,
        max_length=2000,
        description="Customer support message",
    )


# Response schema
class PredictionResponse(BaseModel):
    message: str
    predicted_intent: str
    confidence: float
    model_version: str


@app.get("/")
def home():
    return {
        "message": "Customer Support ML API is running",
        "model_version": MODEL_VERSION,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict(request: PredictionRequest):

    try:
        prediction = model.predict([request.message])[0]

        probabilities = model.predict_proba([request.message])[0]
        confidence = float(max(probabilities))

        return PredictionResponse(
            message=request.message,
            predicted_intent=str(prediction),
            confidence=round(confidence, 4),
            model_version=MODEL_VERSION,
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed.",
        ) from error