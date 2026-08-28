import os
import pandas as pd
import joblib

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "train",
    "training_data.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "sentiment_model.pkl"
)

VECTORIZER_PATH = os.path.join(
    MODEL_DIR,
    "count_vectorizer.pkl"
)


# ============================================================
# MODEL TRAINING
# ============================================================

def train_model():

    print("=" * 60)
    print("WEEK 11 - SENTIMENT MODEL RETRAINING")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Check training dataset
    # --------------------------------------------------------

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"\nTraining dataset not found:\n{DATA_PATH}"
        )

    # --------------------------------------------------------
    # 2. Load dataset
    # --------------------------------------------------------

    df = pd.read_csv(DATA_PATH)

    print(f"\nDataset loaded: {len(df)} rows")

    # --------------------------------------------------------
    # 3. Validate columns
    # --------------------------------------------------------

    required_columns = {"text", "sentiment"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "\nDataset must contain these columns:\n"
            "text\n"
            "sentiment"
        )

    # --------------------------------------------------------
    # 4. Clean missing values
    # --------------------------------------------------------

    df = df.dropna(
        subset=["text", "sentiment"]
    ).copy()

    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = (
        df["sentiment"]
        .astype(str)
        .str.strip()
    )

    # Remove empty text rows
    df = df[df["text"] != ""]

    # --------------------------------------------------------
    # 5. Display sentiment distribution
    # --------------------------------------------------------

    print("\nSentiment distribution:")
    print(
        df["sentiment"]
        .value_counts()
    )

    # --------------------------------------------------------
    # 6. Validate classes
    # --------------------------------------------------------

    unique_classes = sorted(
        df["sentiment"].unique()
    )

    print(
        "\nDetected classes:",
        unique_classes
    )

    if len(unique_classes) != 2:
        raise ValueError(
            "\nExpected exactly two sentiment classes "
            "(Positive and Negative).\n"
            f"Found: {unique_classes}"
        )

    # --------------------------------------------------------
    # 7. Prepare features and labels
    # --------------------------------------------------------

    texts = df["text"]
    labels = df["sentiment"]

    # --------------------------------------------------------
    # 8. Train/Test Split
    # --------------------------------------------------------

    (
        X_train_text,
        X_test_text,
        y_train,
        y_test
    ) = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    print("\nTraining samples:", len(X_train_text))
    print("Testing samples:", len(X_test_text))

    # --------------------------------------------------------
    # 9. Text Vectorization
    # --------------------------------------------------------

    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )

    X_train = vectorizer.fit_transform(
        X_train_text
    )

    X_test = vectorizer.transform(
        X_test_text
    )

    print(
        "\nVocabulary size:",
        len(vectorizer.vocabulary_)
    )

    # --------------------------------------------------------
    # 10. Train Logistic Regression
    # --------------------------------------------------------

    print("\nTraining Logistic Regression model...")

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # 11. Predictions
    # --------------------------------------------------------

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )

    # --------------------------------------------------------
    # 12. Accuracy
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print(
        "\nTest Accuracy:",
        f"{accuracy:.2%}"
    )

    # --------------------------------------------------------
    # 13. Classification Report
    # --------------------------------------------------------

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # 14. Confusion Matrix
    # --------------------------------------------------------

    print("Confusion Matrix:")

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    )

    print(
        f"\nLabels order: {list(model.classes_)}"
    )

    print(cm)

    # --------------------------------------------------------
    # 15. Detailed Error Analysis
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS")
    print("=" * 60)

    error_count = 0

    for text, actual, predicted, probability in zip(
        X_test_text,
        y_test,
        predictions,
        probabilities
    ):

        confidence = float(
            max(probability)
        )

        if actual != predicted:

            error_count += 1

            print("\nERROR", error_count)

            print(
                "Text:",
                text
            )

            print(
                "Actual:",
                actual
            )

            print(
                "Predicted:",
                predicted
            )

            print(
                "Confidence:",
                f"{confidence:.2f}"
            )

            if (
                actual == "Negative"
                and predicted == "Positive"
            ):
                print(
                    "Error Type: False Positive"
                )

            elif (
                actual == "Positive"
                and predicted == "Negative"
            ):
                print(
                    "Error Type: False Negative"
                )

            else:
                print(
                    "Error Type: Classification Error"
                )

    if error_count == 0:
        print(
            "\nNo classification errors "
            "found in the test set."
        )
    else:
        print(
            f"\nTotal classification errors: "
            f"{error_count}"
        )

    # --------------------------------------------------------
    # 16. Model Classes
    # --------------------------------------------------------

    print(
        "\nModel classes:",
        model.classes_
    )

    # --------------------------------------------------------
    # 17. Create model directory
    # --------------------------------------------------------

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 18. Save model
    # --------------------------------------------------------

    joblib.dump(
        model,
        MODEL_PATH
    )

    # --------------------------------------------------------
    # 19. Save vectorizer
    # --------------------------------------------------------

    joblib.dump(
        vectorizer,
        VECTORIZER_PATH
    )

    print("\nModel saved:")
    print(MODEL_PATH)

    print("\nVectorizer saved:")
    print(VECTORIZER_PATH)

    # --------------------------------------------------------
    # 20. Completion
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("MODEL RETRAINING COMPLETED")
    print("=" * 60)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    train_model()