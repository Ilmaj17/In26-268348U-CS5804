
import os
from pathlib import Path

import joblib

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.security.auth import verify_api_key
from app.services.gemini_service import (
    GeminiServiceError,
    generate_support_response,
)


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


# Load approved ML model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Approved model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# Initialise FastAPI
app = FastAPI(
    title="Customer Support AI Assistant API",
    description=(
        "Authenticated ML intent classification "
        "and Gemini-powered customer support responses."
    ),
    version="2.0.0",
)


# Request schemas
class PredictionRequest(BaseModel):
    message: str = Field(
        min_length=3,
        max_length=2000,
        description="Customer support message",
    )


class ResponseRequest(BaseModel):
    message: str = Field(
        min_length=3,
        max_length=2000,
        description="Customer support message",
    )


# Response schemas
class PredictionResponse(BaseModel):
    message: str
    predicted_intent: str
    confidence: float
    model_version: str


class GeminiResponse(BaseModel):
    response: str
    provider: str
    model: str


@app.get("/")
def home():
    return {
        "message": "Customer Support ML API is running",
        "model_version": MODEL_VERSION,
        "foundation_model": "Gemini",
    }


# Existing ML prediction endpoint
@app.post(
    "/predict",
    response_model=PredictionResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict(request: PredictionRequest):

    try:
        prediction = model.predict([request.message])[0]

        probabilities = model.predict_proba(
            [request.message]
        )[0]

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


# New Gemini foundation model endpoint
@app.post(
    "/generate-response",
    response_model=GeminiResponse,
    dependencies=[Depends(verify_api_key)],
)
def generate_response(request: ResponseRequest):

    try:
        generated = generate_support_response(
            request.message
        )

        return GeminiResponse(
            response=generated,
            provider="Google Gemini",
            model=os.getenv(
                "GEMINI_MODEL",
                "gemini-3.5-flash-lite",
            ),
        )

    except GeminiServiceError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error
