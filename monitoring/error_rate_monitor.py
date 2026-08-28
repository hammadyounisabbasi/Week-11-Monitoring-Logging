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
# CONFIDENCE SETTINGS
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

def predict(text):

    start_time = time.perf_counter()

    features = vectorizer.transform([text])

    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]

    confidence = float(max(probabilities))

    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000

    return {
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": latency_ms
    }


# ============================================================
# ERROR RATE MONITORING
# ============================================================

def calculate_error_rate(test_data):

    total_predictions = len(test_data)
    errors = 0

    print("\n" + "=" * 60)
    print("ERROR RATE MONITORING")
    print("=" * 60)

    for text, actual in test_data:

        result = predict(text)

        predicted = result["prediction"]

        if predicted != actual:
            errors += 1
            status = "ERROR"
        else:
            status = "CORRECT"

        print("\nText:", text)
        print("Actual:", actual)
        print("Predicted:", predicted)
        print(
            "Confidence:",
            round(result["confidence"], 2)
        )
        print(
            "Latency:",
            round(result["latency_ms"], 3),
            "ms"
        )
        print("Status:", status)

    # --------------------------------------------------------
    # Error rate
    # --------------------------------------------------------

    error_rate = (
        errors / total_predictions
    ) * 100

    accuracy = (
        (total_predictions - errors)
        / total_predictions
    ) * 100

    print("\n" + "-" * 60)

    print(
        "Total Predictions:",
        total_predictions
    )

    print(
        "Total Errors:",
        errors
    )

    print(
        "Error Rate:",
        f"{error_rate:.2f}%"
    )

    print(
        "Accuracy:",
        f"{accuracy:.2f}%"
    )

    print("-" * 60)


# ============================================================
# TEST DATA
# ============================================================

if __name__ == "__main__":

    test_data = [

        (
            "I absolutely love this quote",
            "Positive"
        ),

        (
            "This is wonderful",
            "Positive"
        ),

        (
            "I hate this",
            "Negative"
        ),

        (
            "This is terrible",
            "Negative"
        ),

        (
            "I am very happy today",
            "Positive"
        ),

        (
            "I am extremely disappointed",
            "Negative"
        ),

        (
            "This was a fantastic experience",
            "Positive"
        ),

        (
            "This was a horrible experience",
            "Negative"
        ),

    ]

    calculate_error_rate(test_data)