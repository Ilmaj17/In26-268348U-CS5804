# AI Customer Support Ticket Triage and Response Assistant

A cost-conscious prototype for the Applied AI Deployment assessment.

## Selected architecture

- **Custom ML model:** TF-IDF + Logistic Regression to classify customer-support intent.
- **Public dataset:** [Bitext Customer Support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).
- **API:** FastAPI.
- **Hosting target:** Render Free Web Service (subject to its published limits).
- **Managed foundation model:** Gemini API, only if the account/project is eligible for its free tier. The application must not enable paid billing.
- **Automation:** GitHub Actions.
- **Privacy tests:** fabricated identifiers only.

## Important cost and privacy notes

1. Render Free services sleep after 15 minutes without inbound traffic and have an ephemeral filesystem. This is suitable for a demonstration, not production.
2. Gemini API free-tier eligibility is account/project dependent. Do not link paid billing or add prepayment for this assessment. If the account is not eligible, keep the FM integration disabled until a genuinely free managed endpoint is selected.
3. Never commit `.env`, API keys, access tokens, or real customer information.
4. The Bitext dataset is listed under `cdla-sharing-1.0`. Review the dataset licence and attribution terms before redistributing the dataset. This starter downloads it at runtime rather than including the original CSV in Git.
5. The included PII-like values are fabricated test fixtures. They must never be replaced with real customer records.

## Repository status

This is the initial project scaffold. The training, evaluation gate, model registry/release process, authenticated inference, Gemini integration and deployment workflows will be implemented and tested in subsequent steps. Do not claim deployment or model performance until those steps have actually succeeded.

## Local setup

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Download and inspect the dataset

```bash
python scripts/download_dataset.py
python scripts/inspect_dataset.py
```

The downloaded CSV is stored under `data/raw/` and is excluded from Git by default. The inspection script prints the available columns, number of rows, missing-value counts and category/intent distributions.

## Run the initial test

```bash
pytest -q
```

## Environment variables

Copy `.env.example` to `.env` for local development. Do not commit `.env`.

```bash
cp .env.example .env
```

`GEMINI_API_KEY` is intentionally blank until a free-tier API key has been verified. `API_BEARER_TOKEN` will be used by the authenticated inference endpoint in a later implementation step.

## Planned delivery stages

1. Repository scaffold, dataset acquisition and synthetic PII test fixtures.
2. Data validation, train/validation/test split, baseline model and evaluation.
3. Evaluation-based registration gate and model versioning/approval.
4. FastAPI inference with bearer-token authentication and local tests.
5. Managed Gemini API integration with redaction, structured-output validation, safety checks and safe dependency-failure handling.
6. Separate GitHub Actions training and deployment workflows.
7. Render deployment, evidence capture, rollback verification plan and five-minute demonstration.

## Attribution

Dataset: Bitext, *Customer Service Tagged Training Dataset for LLM-based Virtual Assistants*, hosted on Hugging Face. See the dataset card and licence before reuse.
