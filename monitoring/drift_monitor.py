import os
import pandas as pd
import joblib
from collections import Counter

from logger import log_event, log_error


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "Week9_Data Pipelines",
    "data",
    "training_data.csv"
)

# If Week9_Data Pipelines is outside this project,
# use the absolute path below instead.
if not os.path.exists(DATA_PATH):

    DATA_PATH = r"D:\Glaxit_intern\Week9_Data Pipelines\data\training_data.csv"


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
# SETTINGS
# ============================================================

DRIFT_THRESHOLD = 0.20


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

except Exception as e:

    log_error(
        f"Drift monitor model loading failed: {e}"
    )

    raise


# ============================================================
# LOAD BASELINE DATA
# ============================================================

def load_baseline():

    if not os.path.exists(DATA_PATH):

        raise FileNotFoundError(
            f"Baseline dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH
    )

    if "text" not in df.columns:
        raise ValueError(
            "Dataset must contain a 'text' column."
        )

    if "sentiment" not in df.columns:
        raise ValueError(
            "Dataset must contain a 'sentiment' column."
        )

    return df


# ============================================================
# PREDICT CURRENT DATA
# ============================================================

def predict_sentiments(texts):

    vectors = vectorizer.transform(
        texts
    )

    predictions = model.predict(
        vectors
    )

    return list(predictions)


# ============================================================
# DISTRIBUTION
# ============================================================

def calculate_distribution(labels):

    counts = Counter(labels)

    total = len(labels)

    return {
        label: count / total
        for label, count in counts.items()
    }


# ============================================================
# DRIFT SCORE
# ============================================================

def calculate_drift(
    baseline_distribution,
    current_distribution
):

    labels = set(
        baseline_distribution.keys()
    ) | set(
        current_distribution.keys()
    )

    drift_score = 0.0

    for label in labels:

        baseline_value = baseline_distribution.get(
            label,
            0.0
        )

        current_value = current_distribution.get(
            label,
            0.0
        )

        drift_score += abs(
            baseline_value - current_value
        )

    return drift_score / 2


# ============================================================
# MAIN DRIFT MONITOR
# ============================================================

def monitor_drift():

    print("=" * 60)
    print("WEEK 11 - MODEL DRIFT MONITORING")
    print("=" * 60)

    try:

        # ----------------------------------------------------
        # BASELINE
        # ----------------------------------------------------

        df = load_baseline()

        baseline_labels = (
            df["sentiment"]
            .astype(str)
            .str.strip()
            .str.capitalize()
            .tolist()
        )

        # ----------------------------------------------------
        # CURRENT DATA
        # ----------------------------------------------------

        current_texts = [

            "I absolutely love this quote",

            "This is a wonderful and inspiring message",

            "I hate this terrible quote",

            "This message is disappointing",

            "I am very happy with this",

            "This is an excellent experience",

            "I really dislike this",

            "This is horrible and frustrating",

            "I enjoyed this very much",

            "This is boring and disappointing"

        ]

        current_predictions = predict_sentiments(
            current_texts
        )

        # ----------------------------------------------------
        # DISTRIBUTIONS
        # ----------------------------------------------------

        baseline_distribution = calculate_distribution(
            baseline_labels
        )

        current_distribution = calculate_distribution(
            current_predictions
        )

        # ----------------------------------------------------
        # DRIFT
        # ----------------------------------------------------

        drift_score = calculate_drift(
            baseline_distribution,
            current_distribution
        )

        if drift_score >= DRIFT_THRESHOLD:

            drift_status = "DRIFT DETECTED"

        else:

            drift_status = "NORMAL"

        # ----------------------------------------------------
        # DISPLAY
        # ----------------------------------------------------

        print(
            f"\nBaseline samples: {len(baseline_labels)}"
        )

        print(
            f"Current samples: {len(current_predictions)}"
        )

        print("\nBaseline distribution:")

        for label, value in baseline_distribution.items():

            print(
                f"  {label}: {value * 100:.2f}%"
            )

        print("\nCurrent prediction distribution:")

        for label, value in current_distribution.items():

            print(
                f"  {label}: {value * 100:.2f}%"
            )

        print(
            f"\nDrift Score: {drift_score:.3f}"
        )

        print(
            f"Threshold: {DRIFT_THRESHOLD:.3f}"
        )

        print(
            f"Drift Status: {drift_status}"
        )

        print("\n" + "=" * 60)

        # ----------------------------------------------------
        # LOG RESULT
        # ----------------------------------------------------

        log_event(
            "Model drift check completed | "
            f"baseline_samples={len(baseline_labels)} | "
            f"current_samples={len(current_predictions)} | "
            f"drift_score={drift_score:.3f} | "
            f"status={drift_status}"
        )

    except Exception as e:

        log_error(
            f"Model drift monitoring failed: {e}"
        )

        print(
            f"\nERROR: {e}"
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    monitor_drift()