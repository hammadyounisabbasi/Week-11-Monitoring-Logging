import os
import joblib


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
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
# CONFIDENCE THRESHOLD
# ============================================================

CONFIDENCE_THRESHOLD = 0.70


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_sentiment(text):

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    # Convert text into features
    features = vectorizer.transform([text])

    # Prediction
    prediction = model.predict(features)[0]

    # Probability
    probabilities = model.predict_proba(features)[0]

    # Highest probability
    confidence = float(max(probabilities))

    # Confidence filtering
    if confidence < CONFIDENCE_THRESHOLD:
        final_sentiment = "Uncertain"
    else:
        final_sentiment = prediction

    return {
        "text": text,
        "sentiment": final_sentiment,
        "raw_prediction": prediction,
        "confidence": round(confidence, 2),
        "threshold": CONFIDENCE_THRESHOLD,
        "status": (
            "confident"
            if confidence >= CONFIDENCE_THRESHOLD
            else "low_confidence"
        )
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    test_quotes = [
        "I absolutely love this quote",
        "This is wonderful",
        "I hate this",
        "This is terrible",
        "I am not sure about this"
    ]

    print("=" * 60)
    print("WEEK 11 - CONFIDENCE FILTERING TEST")
    print("=" * 60)

    for quote in test_quotes:

        result = predict_sentiment(quote)

        print("\nText:", result["text"])
        print("Sentiment:", result["sentiment"])
        print("Raw Prediction:", result["raw_prediction"])
        print("Confidence:", result["confidence"])
        print("Threshold:", result["threshold"])
        print("Status:", result["status"])