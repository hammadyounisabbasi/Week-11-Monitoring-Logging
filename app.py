from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

app = FastAPI(
    title="Sentiment Model API",
    description="Dockerized AI inference service",
    version="1.0.0"
)


MODEL_PATH = "models/sentiment_model.pkl"
VECTORIZER_PATH = "models/count_vectorizer.pkl"


model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


class PredictionRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {
        "message": "Sentiment Model API is running",
        "status": "success"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    text = request.text.strip()

    if not text:
        return {
            "error": "Text cannot be empty"
        }

    vector = vectorizer.transform([text])

    prediction = model.predict(vector)[0]

    probabilities = model.predict_proba(vector)[0]

    confidence = float(max(probabilities))

    return {
        "text": text,
        "sentiment": prediction,
        "confidence": round(confidence, 4)
    }