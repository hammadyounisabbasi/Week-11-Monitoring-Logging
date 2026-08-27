# Week 10 — Dockerized Sentiment Model API

## 📌 Overview

This project is part of **Week 10 — Deployment** of my AI Internship at **Glaxit Software Company**.

The objective of this week is to learn **AI model deployment and containerization** by taking an existing **FastAPI sentiment analysis service** and running it inside a **Docker container**.

The project uses a sentiment model trained on **text/quotes data** and exposes the model through a REST API.

---

## 🎯 Objectives

* Understand Docker and containerization.
* Containerize a FastAPI-based AI inference service.
* Package the sentiment model and vectorizer with the application.
* Create a reproducible Python environment.
* Build and run a Docker image.
* Expose the `/predict` endpoint through Docker.
* Test AI inference using FastAPI Swagger UI.

---

## 🏗️ Project Architecture

```text
             User / Client
                   |
                   | POST /predict
                   ▼
          ┌───────────────────┐
          │  Docker Container │
          │                   │
          │     FastAPI       │
          │        ↓          │
          │    Vectorizer     │
          │        ↓          │
          │  Sentiment Model  │
          │        ↓          │
          │   Prediction      │
          └─────────┬─────────┘
                    |
                    ▼
          Sentiment + Confidence
```

---

## 📁 Project Structure

```text
Week-10-Deployment/
│
├── models/
│   ├── sentiment_model.pkl
│   └── count_vectorizer.pkl
│
├── app.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

### Main Components

| File/Folder        | Purpose                                     |
| ------------------ | ------------------------------------------- |
| `app.py`           | FastAPI application and prediction endpoint |
| `models/`          | Trained sentiment model and vectorizer      |
| `requirements.txt` | Python dependencies                         |
| `Dockerfile`       | Instructions for building the Docker image  |
| `.dockerignore`    | Files excluded from Docker build            |
| `.gitignore`       | Files excluded from Git                     |
| `README.md`        | Project documentation                       |

---

## 🧠 AI Model

The application uses a previously trained sentiment classification model.

The model receives text such as:

```text
"The world as we have created it is a process of our thinking."
```

The API processes the text and returns a sentiment prediction with a confidence score.

> The project uses **quotes/text data**, not movie-review data.

---

## ⚙️ Technologies Used

* Python 3.12
* FastAPI
* Uvicorn
* Scikit-learn
* Joblib
* Docker
* REST API
* Machine Learning
* AI Model Inference

---

# 🚀 Running the Project Locally

## 1. Create Virtual Environment

```bash
python -m venv venv
```

### Windows

```powershell
venv\Scripts\activate
```

---

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Start FastAPI

```bash
uvicorn app:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

---

# 🐳 Docker Deployment

## 1. Build Docker Image

From the project root directory:

```powershell
docker build -t sentiment-api .
```

Check the image:

```powershell
docker images
```

---

## 2. Run Docker Container

```powershell
docker run -d -p 8000:8000 --name sentiment-api-container sentiment-api
```

Check running containers:

```powershell
docker ps
```

---

## 3. Open API

Open:

```text
http://localhost:8000
```

Swagger UI:

```text
http://localhost:8000/docs
```

---

# 🔮 API Usage

## POST `/predict`

### Request

```json
{
  "text": "The world as we have created it is a process of our thinking."
}
```

### Response

```json
{
  "text": "The world as we have created it is a process of our thinking.",
  "sentiment": "Positive",
  "confidence": 0.85
}
```

The exact prediction and confidence depend on the trained model.

---

# ❤️ Health Check

The API also provides:

```text
GET /health
```

Example response:

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

This endpoint can be used to verify that the API and model are running correctly inside the container.

---

# 🔍 Docker Commands

### View running containers

```powershell
docker ps
```

### View all containers

```powershell
docker ps -a
```

### View container logs

```powershell
docker logs sentiment-api-container
```

### Stop container

```powershell
docker stop sentiment-api-container
```

### Start container again

```powershell
docker start sentiment-api-container
```

### Remove container

```powershell
docker rm sentiment-api-container
```

---

# 📊 Deployment Workflow

```text
Existing Sentiment Model
          ↓
      FastAPI API
          ↓
       Dockerfile
          ↓
     Docker Build
          ↓
     Docker Image
          ↓
   Docker Container
          ↓
    /predict Endpoint
          ↓
     AI Inference
```

---

# 🎓 Learning Outcomes

Through this project, I learned:

* Fundamentals of Docker.
* Containerization of Python applications.
* Docker images and containers.
* Creating and using a Dockerfile.
* Managing application dependencies.
* Running FastAPI inside Docker.
* Deploying machine-learning inference services.
* Mapping container ports to the host machine.
* Testing containerized APIs.
* Using Swagger for API testing.
* Understanding reproducible AI deployment environments.

---

# 🏁 Conclusion

This project demonstrates the deployment stage of the sentiment-analysis workflow. An existing **FastAPI sentiment model API** is packaged with its dependencies and model artifacts into a Docker image and executed as an isolated container.

The project provides practical experience in moving an AI model from a local development environment toward a **portable and reproducible deployment environment**.

---

## 👨‍💻 Author

**Hammad Younis Abbasi**

AI Intern — Glaxit Software Company

**Week 10 — Deployment**

> Containerizing AI inference services using Docker.
