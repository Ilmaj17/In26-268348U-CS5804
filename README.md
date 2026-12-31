# AI Customer Support Ticket Triage and Response Assistant

A cloud-deployed AI prototype developed for the MSc Applied AI Deployment assessment. The system combines a custom machine learning classifier with a managed Google Gemini foundation model to support customer-service workflows.

## 1. Project Overview

The application provides two main capabilities:

1. **Customer Support Intent Classification:** A TF-IDF and Logistic Regression model classifies customer messages into predefined support intents and returns a confidence score.
2. **AI-Generated Support Responses:** Google Gemini generates concise customer-support responses based on customer messages after basic PII masking and application-level safety validation.

The application exposes both capabilities through authenticated FastAPI endpoints and is deployed on Render.

## 2. System Architecture

The system consists of:

- Public Bitext customer-support dataset.
- Python-based ML training and evaluation pipeline.
- Evaluation-based model approval and versioned model artifacts.
- GitHub Actions training and separate deployment workflows.
- GitHub Container Registry (GHCR) for Docker images.
- Render hosting the FastAPI application.
- Google Gemini API for foundation-model response generation.

See [docs/architecture.md](docs/architecture.md) for the architecture diagram.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.10 |
| ML model | TF-IDF + Logistic Regression |
| Dataset | Bitext Customer Support |
| API framework | FastAPI |
| Foundation model | Google Gemini |
| Foundation model SDK | Google Gen AI SDK |
| Containerisation | Docker |
| CI/CD | GitHub Actions |
| Container registry | GitHub Container Registry |
| Cloud hosting | Render |
| Testing | Pytest |

## 4. Dataset and Model Evaluation

Dataset: [Bitext Customer Support Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

The processed training dataset contained 24,635 usable records across 27 intents.

The v1 model achieved the following held-out test results:

| Metric | Result | Release threshold |
|---|---:|---:|
| Accuracy | 0.9884 | 0.85 |
| Macro F1 | 0.9882 | 0.80 |
| Weighted F1 | 0.9884 | 0.85 |

The model passed the evaluation gate and was approved for registration.

A failed evaluation scenario was also tested locally by temporarily increasing the accuracy threshold to 0.9999, resulting in model rejection.

## 5. Repository Structure

```text
ai-customer-support-assistant/
│
├── app/
│   ├── main.py
│   ├── security/
│   │   └── auth.py
│   └── services/
│       └── gemini_service.py
│
├── data/
│   ├── augmentation_train.csv
│   ├── ood_test.csv
│   └── synthetic_test_data.jsonl
│
├── ml/
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── evaluate_ood.py
│   └── test_predictions.py
│
├── pipelines/
│   └── run_pipeline.py
│
├── tests/
│   ├── test_synthetic_data.py
│   └── test_gemini_safety.py
│
├── docs/
│   ├── architecture.md
│   ├── technical-decision-note.md
│   └── evidence/
│
├── .github/
│   └── workflows/
│
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## 6. Local Setup and Execution

### Prerequisites

- Python 3.10
- Git
- Docker (optional for local container testing)
- Google Gemini API key with eligible free-tier access

### Create and activate the virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Download the dataset

```powershell
python scripts/download_dataset.py
```

The raw dataset is stored under `data/raw/` and excluded from Git.

### Run the ML pipeline

```powershell
python pipelines/run_pipeline.py v2
```

The pipeline performs training, evaluation and evaluation-based model registration.

### Run automated tests

```powershell
python -m pytest -v
```

### Configure environment variables

Create a local `.env` file using `.env.example` as a reference.

Required configuration:

```env
MODEL_VERSION=v2
SUPPORT_API_KEY=your_local_api_key
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Use your configured Gemini model name if it differs from the example.

Never commit `.env` or expose API keys in source code, screenshots or documentation.

### Start the FastAPI application

```powershell
uvicorn app.main:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## 7. API Endpoints

All inference endpoints require the `X-API-Key` request header.

### ML intent prediction

`POST /predict`

Example request:

```json
{
  "message": "Where is my order?"
}
```

Returns the predicted support intent, confidence score and model version.

### Gemini response generation

`POST /generate-response`

Example request:

```json
{
  "message": "I need help tracking my order."
}
```

Returns a generated customer-support response and foundation-model information.

## 8. Foundation Model Safety Controls

The Gemini integration includes:

- Email and phone-number masking before external API invocation.
- Instructions against requesting passwords, authentication codes and payment-card details.
- Response validation for empty and excessively long outputs.
- Rejection of responses matching defined unsafe-output patterns.
- Controlled HTTP 503 error handling when the foundation-model service fails.

These are basic application-level controls and do not provide comprehensive PII detection or content moderation.

## 9. CI/CD and Cloud Deployment

The project uses two separate GitHub Actions workflows.

**ML Training Workflow**
- Downloads the public dataset.
- Trains and evaluates the model.
- Applies the evaluation gate.
- Registers approved model artifacts.
- Uploads versioned model artifacts.

**Model Deployment Workflow**
- Downloads an approved training artifact.
- Verifies approval metadata and SHA-256 checksum.
- Builds the Docker image.
- Publishes the image to GitHub Container Registry.

The Render service deploys the published Docker image.

## 10. Rollback Strategy

A previous approved model version can be restored by retrieving its approved artifact, building a Docker image containing that version and deploying it to Render.

Rollback verification includes:

1. Checking the active model version through the API root endpoint.
2. Performing an authenticated prediction.
3. Confirming that the expected model version and prediction are returned.

A live rollback was not required or performed for this assessment.

## 11. Supporting Evidence

Screenshots and supporting evidence are maintained in:

[`docs/evidence/`](docs/evidence/)

Evidence includes:

- GitHub Actions training and deployment results.
- Approved model artifacts and evaluation results.
- Successful authenticated ML inference.
- Unauthorized API access rejection.
- Successful Gemini response generation.
- PII masking demonstration.
- Automated Gemini safety and failure-handling tests.

## 12. Implementation Contributions and Attribution

The project uses established open-source libraries and services, including scikit-learn, FastAPI, Docker, GitHub Actions and the Google Gen AI SDK.

Project-specific contributions include dataset preparation, model training and evaluation, evaluation-based model registration, versioned deployment automation, authenticated API development, Gemini integration, PII masking, output validation and automated safety tests.

The Bitext dataset is publicly available on Hugging Face. Refer to its dataset card and licence for attribution and reuse conditions.

## 13. Cost and Privacy Considerations

- Render Free is used for demonstration hosting, subject to its usage limits.
- Gemini API access is restricted to eligible free-tier usage without enabling paid billing.
- Synthetic PII values are used for testing.
- API keys and credentials are stored as environment variables and are not committed to the repository.
- The application is an academic prototype and is not intended for handling real customer data without additional security and privacy controls.