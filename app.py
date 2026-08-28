from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os
import time

from monitoring.logger import (
    log_prediction,
    log_error,
    log_event
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Sentiment Model API",
    description="AI inference service with monitoring and logging",
    version="2.0.0"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "sentiment_model.pkl"
)

VECTORIZER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "count_vectorizer.pkl"
)


# ============================================================
# MONITORING CONFIGURATION
# ============================================================

CONFIDENCE_THRESHOLD = 0.70


# ============================================================
# LOAD MODEL
# ============================================================

try:

    model = joblib.load(
        MODEL_PATH
    )

    vectorizer = joblib.load(
        VECTORIZER_PATH
    )

    log_event(
        "Sentiment model and vectorizer loaded successfully."
    )

except Exception as e:

    log_error(
        f"Model loading failed: {e}"
    )

    raise


# ============================================================
# REQUEST MODEL
# ============================================================

class PredictionRequest(BaseModel):

    text: str


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Sentiment Model API is running",
        "status": "success",
        "monitoring": True
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "monitoring_enabled": True
    }


# ============================================================
# PREDICTION
# ============================================================

@app.post("/predict")
def predict(request: PredictionRequest):

    try:

        text = request.text.strip()

        # ----------------------------------------------------
        # EMPTY TEXT CHECK
        # ----------------------------------------------------

        if not text:

            log_error(
                "Prediction request rejected: empty text."
            )

            return {
                "error": "Text cannot be empty"
            }

        # ----------------------------------------------------
        # START LATENCY TIMER
        # ----------------------------------------------------

        start_time = time.perf_counter()

        # ----------------------------------------------------
        # TEXT VECTORIZATION
        # ----------------------------------------------------

        vector = vectorizer.transform(
            [text]
        )

        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(
            vector
        )[0]

        probabilities = model.predict_proba(
            vector
        )[0]

        confidence = float(
            max(probabilities)
        )

        # ----------------------------------------------------
        # CALCULATE LATENCY
        # ----------------------------------------------------

        end_time = time.perf_counter()

        latency_ms = (
            end_time - start_time
        ) * 1000

        # ----------------------------------------------------
        # CONFIDENCE FILTERING
        # ----------------------------------------------------

        if confidence < CONFIDENCE_THRESHOLD:

            final_sentiment = "Uncertain"
            status = "low_confidence"

        else:

            final_sentiment = prediction
            status = "confident"

        # ----------------------------------------------------
        # LOG PREDICTION
        # ----------------------------------------------------

        log_prediction(
            text=text,
            prediction=final_sentiment,
            confidence=confidence,
            latency_ms=latency_ms,
            status=status
        )

        # ----------------------------------------------------
        # API RESPONSE
        # ----------------------------------------------------

        return {

            "text": text,

            "sentiment": final_sentiment,

            "raw_prediction": prediction,

            "confidence": round(
                confidence,
                4
            ),

            "latency_ms": round(
                latency_ms,
                3
            ),

            "status": status,

            "confidence_threshold":
                CONFIDENCE_THRESHOLD
        }

    except Exception as e:

        log_error(
            f"Prediction failed: {e}"
        )

        return {
            "error": "Prediction failed",
            "details": str(e)
        }


# ============================================================
# STARTUP EVENT
# ============================================================

@app.on_event("startup")
def startup_event():

    log_event(
        "FastAPI Sentiment Monitoring API started."
    )