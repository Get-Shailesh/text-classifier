"""
main.py — FastAPI service that serves the text classifier over HTTP.

Concepts: FastAPI, Pydantic schemas, dependency injection,
          lifespan events, async endpoints, HTTP status codes,
          error handling, environment variables.
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

load_dotenv()   # reads .env file into os.environ

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("MODEL_NAME", "distilbert-base-uncased-finetuned-sst-2-english")
USE_MOCK = os.getenv("USE_MOCK", "true").lower() == "true"   # set to false in production


# ── Pydantic schemas (request & response shapes) ─────────────────────────────

class PredictRequest(BaseModel):
    """Validates and documents the /predict request body."""
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Text to classify",
        examples=["I love this product!"],
    )

    @field_validator("text")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("text cannot be blank")
        return stripped


class BatchPredictRequest(BaseModel):
    """Validates a list of texts for batch prediction."""
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=64,
        description="List of texts to classify (max 64)",
    )

    @field_validator("texts")
    @classmethod
    def texts_not_empty(cls, v: list[str]) -> list[str]:
        cleaned = [t.strip() for t in v if t and t.strip()]
        if not cleaned:
            raise ValueError("No valid texts provided")
        return cleaned


class PredictionResponse(BaseModel):
    """Structured response for a single prediction."""
    text: str
    label: str
    confidence: float
    all_scores: dict[str, float]
    model: str
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Structured response for batch predictions."""
    results: list[PredictionResponse]
    total: int
    model: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model: str
    model_loaded: bool
    uptime_seconds: float


class EvalResponse(BaseModel):
    accuracy: float
    per_class: dict[str, float]
    num_samples: int
    model: str


# ── App state ─────────────────────────────────────────────────────────────────

_state: dict = {}   # holds classifier and startup time


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan handler: runs startup code before the app accepts requests,
    and teardown after it shuts down.
    FastAPI's modern replacement for @app.on_event("startup").
    """
    logger.info("Starting up — loading model...")
    _state["start_time"] = time.time()

    if USE_MOCK:
        from app.classifier import MockTextClassifier
        classifier = MockTextClassifier(model_name=MODEL_NAME).load()
    else:
        from app.classifier import TextClassifier
        classifier = TextClassifier(model_name=MODEL_NAME).load()

    _state["classifier"] = classifier
    logger.info(f"Ready — {classifier}")

    yield   # ← app runs here, handling requests

    logger.info("Shutting down")
    _state.clear()


# ── App instance ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Text Classifier API",
    description="Sentiment / text classification powered by HuggingFace transformers",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Helper ────────────────────────────────────────────────────────────────────

def get_classifier():
    """Dependency-style helper — raises 503 if model isn't loaded yet."""
    clf = _state.get("classifier")
    if clf is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return clf


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Meta"])
async def health():
    """Check if the service is alive and the model is loaded."""
    clf = _state.get("classifier")
    uptime = time.time() - _state.get("start_time", time.time())
    return HealthResponse(
        status="ok",
        model=MODEL_NAME,
        model_loaded=clf is not None,
        uptime_seconds=round(uptime, 1),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(body: PredictRequest):
    """
    Classify a single text string.

    Returns the predicted label, confidence score, and scores for all labels.
    """
    clf = get_classifier()
    t0 = time.time()

    try:
        result = clf.predict(body.text)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Inference error")

    latency = round((time.time() - t0) * 1000, 2)
    return PredictionResponse(
        text=result.text,
        label=result.label,
        confidence=result.confidence,
        all_scores=result.all_scores,
        model=MODEL_NAME,
        latency_ms=latency,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch(body: BatchPredictRequest):
    """
    Classify up to 64 texts in one request.

    More efficient than calling /predict in a loop because the
    HuggingFace pipeline can batch internally on GPU.
    """
    clf = get_classifier()
    t0 = time.time()

    try:
        results = clf.predict_batch(body.texts)
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Batch inference error")

    latency = round((time.time() - t0) * 1000, 2)
    responses = [
        PredictionResponse(
            text=r.text,
            label=r.label,
            confidence=r.confidence,
            all_scores=r.all_scores,
            model=MODEL_NAME,
            latency_ms=latency,
        )
        for r in results
    ]
    return BatchPredictionResponse(
        results=responses,
        total=len(responses),
        model=MODEL_NAME,
        latency_ms=latency,
    )


@app.get("/evaluate", response_model=EvalResponse, tags=["Evaluation"])
async def evaluate():
    """
    Evaluate the model on a small hardcoded test set.
    In production this would load a held-out validation set from disk.
    """
    clf = get_classifier()

    test_texts = [
        "Amazing product, love it!",
        "Terrible, broke immediately.",
        "Average, nothing special.",
        "Best purchase ever!",
        "Worst product I've bought.",
    ]
    true_labels = ["positive", "negative", "neutral", "positive", "negative"]

    results = clf.predict_batch(test_texts)
    predicted = [r.label for r in results]
    correct = np.array(predicted) == np.array(true_labels)
    accuracy = float(np.mean(correct))

    per_class: dict[str, float] = {}
    for label in set(true_labels):
        mask = np.array(true_labels) == label
        per_class[label] = float(np.mean(np.array(predicted)[mask] == np.array(true_labels)[mask]))

    return EvalResponse(
        accuracy=round(accuracy, 4),
        per_class={k: round(v, 4) for k, v in per_class.items()},
        num_samples=len(test_texts),
        model=MODEL_NAME,
    )


@app.get("/labels", tags=["Meta"])
async def get_labels():
    """Return the list of labels this model can predict."""
    clf = get_classifier()
    if hasattr(clf, 'label_encoder') and clf.label_encoder:
        return {"labels": list(clf.label_encoder.classes_)}
    return {"labels": ["positive", "negative", "neutral"]}
