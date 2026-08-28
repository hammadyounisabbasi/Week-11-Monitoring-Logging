# Week 11 — Monitoring + Logging

## AI Internship — Model Monitoring and Logging

This project implements a monitoring and logging layer for an AI-powered sentiment analysis system. The purpose of this week’s task was to monitor model behavior after deployment and track important inference metrics such as prediction latency, model confidence, error rate, and model drift.

The system is integrated with a **FastAPI-based sentiment inference service** and uses a trained Machine Learning sentiment classification model.

---

## 🎯 Objectives

The main objectives of Week 11 were:

* Implement application and prediction logging
* Track prediction latency
* Monitor model confidence
* Implement confidence filtering
* Calculate prediction error rate
* Perform basic model drift monitoring
* Integrate monitoring with the FastAPI inference API
* Maintain logs for debugging and performance analysis

---

## 🏗️ System Architecture

```text
                         ┌──────────────────────┐
                         │      Client/User     │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │       FastAPI        │
                         │    /predict API      │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ Text Vectorization   │
                         │  CountVectorizer     │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ Sentiment ML Model   │
                         │ Logistic Regression  │
                         └──────────┬───────────┘
                                    │
                     ┌──────────────┼──────────────┐
                     ▼              ▼              ▼
              ┌────────────┐ ┌────────────┐ ┌─────────────┐
              │ Confidence │ │  Latency   │ │    Error    │
              │ Monitoring │ │ Monitoring │ │   Tracking  │
              └──────┬─────┘ └──────┬─────┘ └──────┬──────┘
                     │              │              │
                     └──────────────┼──────────────┘
                                    ▼
                         ┌──────────────────────┐
                         │    Logging System    │
                         │      app.log         │
                         └──────────────────────┘

                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   Drift Monitoring   │
                         │ Baseline vs Current  │
                         └──────────────────────┘
```

---

## 📂 Project Structure

```text
Week-11-Monitoring-Logging/
│
├── monitoring/
│   ├── logger.py
│   ├── confidence_filter.py
│   ├── latency_monitor.py
│   ├── error_rate_monitor.py
│   └── drift_monitor.py
│
├── models/
│   ├── sentiment_model.pkl
│   └── count_vectorizer.pkl
│
├── logs/
│   └── app.log
│
├── app.py
├── train_model.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

---

# 🔍 Monitoring Features

## 1. Application Logging

The monitoring system records important system events inside:

```text
logs/app.log
```

The logger records:

* System startup
* Model loading
* Prediction requests
* Prediction results
* Confidence values
* Prediction latency
* Confidence status
* Errors
* Model drift results

Example:

```text
2026-08-28 20:57:12 | INFO | PREDICTION |
text='I absolutely love this quote' |
prediction=Positive |
confidence=0.75 |
latency_ms=34.279 |
status=confident
```

---

# 📊 2. Prediction Latency Monitoring

Prediction latency measures how long the Machine Learning model takes to process an inference request.

The system uses Python's high-resolution performance timer to calculate latency in milliseconds.

Example:

```text
Text: I absolutely love this quote
Sentiment: Positive
Confidence: 0.75
Latency: 25.3 ms
```

An average latency can also be calculated across multiple predictions.

Example test result:

```text
Average Prediction Latency: 6.721 ms
```

This metric can help identify performance degradation in the inference service.

---

# 🎯 3. Confidence Monitoring

Model confidence represents how strongly the classifier favors its predicted class.

A confidence threshold of:

```text
0.70
```

is used in the monitoring system.

If:

```text
confidence >= 0.70
```

the prediction is considered:

```text
confident
```

If:

```text
confidence < 0.70
```

the result is returned as:

```text
Uncertain
```

while the original prediction is preserved as `raw_prediction`.

Example:

```json
{
  "sentiment": "Uncertain",
  "raw_prediction": "Positive",
  "confidence": 0.62,
  "status": "low_confidence"
}
```

This prevents low-confidence predictions from being treated as fully reliable results.

---

# ❌ 4. Error Rate Monitoring

The error monitoring component compares the actual sentiment label with the model's predicted sentiment.

The following metrics are calculated:

* Total predictions
* Total errors
* Error rate
* Accuracy

Formula:

```text
Error Rate = Incorrect Predictions / Total Predictions × 100
```

During testing, the monitoring system processed 8 sample predictions:

```text
Total Predictions: 8
Total Errors: 0
Error Rate: 0.00%
Accuracy: 100.00%
```

These values represent the specific monitoring test batch and should not be interpreted as the overall model test accuracy.

---

# 🔄 5. Model Retraining and Evaluation

The sentiment model was retrained using the available sentiment dataset.

Training dataset:

```text
Total samples: 78
Positive: 39
Negative: 39
```

The dataset was balanced between Positive and Negative classes.

The retrained model uses:

```text
Algorithm: Logistic Regression
Feature Extraction: CountVectorizer
Classes: Negative, Positive
```

The recorded test evaluation was:

```text
Test Accuracy: 50.00%
```

Classification results:

```text
              precision    recall  f1-score

Negative       0.50      0.25      0.33
Positive       0.50      0.75      0.60

Accuracy                  0.50
```

Error analysis was also performed to identify examples where the model predicted the wrong sentiment.

This evaluation demonstrates why monitoring is important: a model can successfully run as an API while still requiring continuous performance observation.

---

# 📉 6. Model Drift Monitoring

Model drift monitoring checks whether the distribution of current model predictions has changed compared with the baseline sentiment distribution.

The baseline dataset contained:

```text
20 samples

Positive: 50%
Negative: 50%
```

The current test batch contained:

```text
10 samples

Positive: 50%
Negative: 50%
```

The calculated drift score was:

```text
Drift Score: 0.000
Threshold: 0.200
Drift Status: NORMAL
```

Since:

```text
0.000 < 0.200
```

no distribution drift was detected in this test batch.

The result is also written to the application log.

Example:

```text
Model drift check completed |
baseline_samples=20 |
current_samples=10 |
drift_score=0.000 |
status=NORMAL
```

---

# 🚀 FastAPI Inference Service

The project uses **FastAPI** as the inference service.

### Start the API

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Then start the FastAPI application:

```powershell
python -m uvicorn app:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

# 🧪 Testing the API

Open:

```text
http://127.0.0.1:8000/docs
```

Select:

```text
POST /predict
```

Example request:

```json
{
  "text": "I absolutely love this quote"
}
```

The API returns information such as:

```json
{
  "text": "I absolutely love this quote",
  "sentiment": "Positive",
  "raw_prediction": "Positive",
  "confidence": 0.75,
  "latency_ms": 2.341,
  "status": "confident",
  "confidence_threshold": 0.7
}
```

---

# 🩺 Health Check

The API also provides:

```text
GET /health
```

Example response:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "monitoring_enabled": true
}
```

---

# 🛠️ Technologies Used

* Python 3.12
* FastAPI
* Uvicorn
* Scikit-learn
* Pandas
* NumPy
* Joblib
* CountVectorizer
* Logistic Regression
* Docker
* PowerShell
* Python Logging

---

# 📦 Installation

Clone the repository:

```bash
git clone <your-repository-url>
```

Navigate to the project:

```bash
cd Week-11-Monitoring-Logging
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Monitoring Components

### Confidence Filtering

```powershell
python monitoring\confidence_filter.py
```

### Latency Monitoring

```powershell
python monitoring\latency_monitor.py
```

### Error Rate Monitoring

```powershell
python monitoring\error_rate_monitor.py
```

### Model Drift Monitoring

```powershell
python monitoring\drift_monitor.py
```

### Start FastAPI

```powershell
python -m uvicorn app:app --reload
```

---

# 📝 Logging Verification

To view the latest application logs:

```powershell
Get-Content logs\app.log -Tail 20
```

Example monitored information:

```text
SYSTEM
PREDICTION
confidence
latency_ms
status
ERROR
model drift
```

---

# 📈 Week 11 Deliverables

The following internship requirements were implemented:

| Requirement                 | Status      |
| --------------------------- | ----------- |
| Add application logs        | ✅ Completed |
| Track prediction latency    | ✅ Completed |
| Track model confidence      | ✅ Completed |
| Track error rate            | ✅ Completed |
| Confidence filtering        | ✅ Completed |
| Model drift monitoring      | ✅ Completed |
| FastAPI integration         | ✅ Completed |
| Prediction logging          | ✅ Completed |
| Model retraining/evaluation | ✅ Completed |
| Error analysis              | ✅ Completed |

---

# 🎓 Learning Outcomes

Through this task, the following concepts were practiced:

1. Understanding why deployed AI models require continuous monitoring.
2. Measuring prediction latency.
3. Tracking model confidence.
4. Identifying low-confidence predictions.
5. Measuring prediction error rate.
6. Performing basic model drift detection.
7. Implementing structured application logging.
8. Integrating monitoring with a FastAPI inference service.
9. Performing model retraining and error analysis.
10. Understanding the difference between model accuracy and monitoring metrics.

---

# ⚠️ Important Note

The **50% test accuracy** reported during model evaluation reflects the performance of the current training/testing dataset and should not be confused with the separate **100% accuracy of the 8-sample error-monitoring test batch**.

The monitoring system itself is functioning correctly, but the model evaluation results indicate that the sentiment model would benefit from a larger and more diverse training dataset before production use.

---

# 📌 Conclusion

Week 11 focused on adding observability to the AI inference system.

The final implementation combines:

```text
FastAPI
   ↓
Sentiment Model
   ↓
Prediction
   ↓
Confidence Monitoring
   ↓
Latency Monitoring
   ↓
Error Monitoring
   ↓
Logging
   ↓
Model Drift Monitoring
```

The system can now record prediction behavior, identify low-confidence results, measure inference latency, calculate error rates, and monitor changes in prediction distributions.

This provides a foundation for maintaining and improving an AI model after deployment.

---

## 👨‍💻 Author

**Hammad Younis Abbasi**

AI Intern | Machine Learning | NLP | AI Systems

---

## 📂 Project Repository

The complete Week 11 project is available on GitHub.

**Repository:**
`https://github.com/hammadyounisabbasi/Week-11-Monitoring-Logging`
