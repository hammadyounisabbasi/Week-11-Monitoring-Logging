import os
import time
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
# LOAD MODEL
# ============================================================

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


# ============================================================
# LATENCY MONITOR
# ============================================================

def predict_with_latency(text):

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    # Start timer
    start_time = time.perf_counter()

    # Vectorize input
    features = vectorizer.transform([text])

    # Predict
    prediction = model.predict(features)[0]

    # Calculate probabilities
    probabilities = model.predict_proba(features)[0]

    confidence = float(max(probabilities))

    # Stop timer
    end_time = time.perf_counter()

    # Calculate latency in milliseconds
    latency_ms = (end_time - start_time) * 1000

    return {
        "text": text,
        "sentiment": prediction,
        "confidence": round(confidence, 2),
        "latency_ms": round(latency_ms, 3)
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
        "I am very happy today"
    ]

    print("=" * 60)
    print("WEEK 11 - PREDICTION LATENCY MONITOR")
    print("=" * 60)

    total_latency = 0

    for quote in test_quotes:

        result = predict_with_latency(quote)

        total_latency += result["latency_ms"]

        print("\nText:", result["text"])
        print("Sentiment:", result["sentiment"])
        print("Confidence:", result["confidence"])
        print("Latency:", result["latency_ms"], "ms")

    # Average latency
    average_latency = total_latency / len(test_quotes)

    print("\n" + "-" * 60)
    print(
        "Average Prediction Latency:",
        round(average_latency, 3),
        "ms"
    )
    print("-" * 60)