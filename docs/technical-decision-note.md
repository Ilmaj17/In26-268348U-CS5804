# Technical Decision Note (draft)

## Use case
Classify customer-support tickets into the intent taxonomy and use a managed foundation model to produce a concise summary and a suggested response for human review.

## Decisions
- TF-IDF + Logistic Regression is a lightweight, explainable baseline that can run on CPU.
- Bitext's public synthetic customer-support dataset provides labelled `instruction`, `category`, `intent` and `response` fields. The dataset card lists 26,872 examples, 27 intents and 10 categories.
- FastAPI exposes inference; Render Free is the demonstration hosting target.
- Gemini is the intended managed foundation model only if free-tier API access is available without enabling paid billing.

## Release criteria (proposed; results must be measured)
- Macro F1 >= 0.80 and weighted F1 >= 0.85 on a held-out test set.
- All automated tests pass.
- Model artefact loads and inference smoke test succeeds.
- A failed evaluation must block registration/approval and deployment.

## Foundation-model controls (to implement)
- Redact fabricated/test PII before any external API call.
- Validate response schema and length; reject empty or malformed output.
- Apply safety checks before returning generated content.
- On timeout, quota exhaustion, 4xx/5xx or unavailable provider, return a safe fallback and never expose raw provider errors or secrets.

## Rollback (to implement and verify)
Keep immutable model versions and a record of the currently approved version. Deployment must reference an explicit approved version. To roll back, redeploy the prior approved artefact/version and verify the active model version plus a known-input prediction. A live rollback is not required by the assessment.
