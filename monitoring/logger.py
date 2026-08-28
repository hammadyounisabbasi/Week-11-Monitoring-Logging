import os
import logging
from logging.handlers import RotatingFileHandler


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

LOG_DIR = os.path.join(
    BASE_DIR,
    "logs"
)

LOG_FILE = os.path.join(
    LOG_DIR,
    "app.log"
)


# ============================================================
# CREATE LOG DIRECTORY
# ============================================================

os.makedirs(
    LOG_DIR,
    exist_ok=True
)


# ============================================================
# LOGGER CONFIGURATION
# ============================================================

logger = logging.getLogger(
    "sentiment_monitor"
)

logger.setLevel(
    logging.INFO
)


# Prevent duplicate handlers
if not logger.handlers:

    handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )

    formatter = logging.Formatter(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    )

    handler.setFormatter(
        formatter
    )

    logger.addHandler(
        handler
    )


# ============================================================
# LOG PREDICTION
# ============================================================

def log_prediction(
    text,
    prediction,
    confidence,
    latency_ms,
    status
):

    logger.info(
        "PREDICTION | "
        "text=%r | "
        "prediction=%s | "
        "confidence=%.2f | "
        "latency_ms=%.3f | "
        "status=%s",
        text,
        prediction,
        confidence,
        latency_ms,
        status
    )


# ============================================================
# LOG ERROR
# ============================================================

def log_error(
    error_message
):

    logger.error(
        "ERROR | %s",
        error_message
    )


# ============================================================
# LOG SYSTEM EVENT
# ============================================================

def log_event(
    message
):

    logger.info(
        "SYSTEM | %s",
        message
    )


# ============================================================
# TEST LOGGER
# ============================================================

if __name__ == "__main__":

    log_event(
        "Week 11 monitoring logger started."
    )

    log_prediction(
        text="I absolutely love this quote",
        prediction="Positive",
        confidence=0.75,
        latency_ms=2.31,
        status="confident"
    )

    log_prediction(
        text="I hate this",
        prediction="Negative",
        confidence=0.59,
        latency_ms=1.84,
        status="low_confidence"
    )

    log_error(
        "Example monitoring error."
    )

    print(
        "Logging test completed."
    )

    print(
        f"Log file: {LOG_FILE}"
    )