# Technical Decision Note

## 1. Use Case and Scope

The project implements a customer-support ticket classification and response assistant. Customer support messages are classified into predefined intents using a custom machine learning model. A managed foundation model generates concise customer-support responses to assist the support workflow.

The target users are customer-support teams. The Bitext Customer Support dataset is used for model training, and the application is deployed using Render.

## 2. Architecture and Technology Decisions

- **Custom ML model:** TF-IDF with Logistic Regression was selected as a lightweight, interpretable CPU-based classifier.
- **Dataset:** The publicly available Bitext Customer Support dataset was used. The processed dataset contained 24,635 usable records across 27 intents.
- **API:** FastAPI provides separate authenticated endpoints for ML prediction and foundation-model response generation.
- **Cloud hosting:** Render hosts the containerised FastAPI application.
- **Foundation model:** Google's managed Gemini API is integrated using the Google Gen AI SDK. Free-tier access is used without enabling paid billing.
- **CI/CD:** GitHub Actions executes the training and evaluation pipeline. A separate deployment workflow verifies the approved model artifact and its checksum before building and publishing the Docker image to GitHub Container Registry.

## 3. Model Evaluation and Release Criteria

The model is evaluated using accuracy, macro F1 and weighted F1 on held-out validation and test datasets.

The release thresholds are:

- Accuracy ≥ 0.85
- Macro F1 ≥ 0.80
- Weighted F1 ≥ 0.85

The v1 model achieved the following test results:

- Accuracy: 0.9884
- Macro F1: 0.9882
- Weighted F1: 0.9884

The model passed the evaluation gate and was approved for registration. Model artifacts, evaluation metrics and metadata are versioned. A failed evaluation prevents model approval and registration.

A local failure scenario was demonstrated by temporarily setting the accuracy threshold to 0.9999, causing the model to be rejected.

## 4. Foundation Model Safety Controls

The Gemini integration applies the following controls:

- **PII protection:** Email addresses and phone numbers are masked before customer messages are sent to the external foundation-model API.
- **Prompt instructions:** The model is instructed not to request passwords, authentication codes or payment card details, and not to claim that actions have been completed without confirmation.
- **Output validation:** Empty responses, responses exceeding 3,000 characters and responses matching defined unsafe-output patterns are rejected.
- **Dependency failure handling:** Provider and generation errors are caught and converted into a controlled HTTP 503 response without exposing raw provider errors or secrets.

Automated tests verify PII masking, unsafe-output rejection, empty and excessively long response rejection, valid response acceptance and simulated dependency failure handling.

These controls provide basic application-level protection. The PII masking patterns and unsafe-output checks are not a comprehensive privacy or content-safety solution.

## 5. Deployment and Rollback Strategy

The approved model is stored as a versioned artifact. The deployment workflow verifies the model approval status, version and SHA-256 checksum before publishing the Docker image.

To roll back, the previous approved model artifact would be retrieved and used to build a Docker image containing that model version. The previous image would then be deployed to Render.

Rollback verification would include checking the active model version through the API root endpoint and executing an authenticated prediction using a known test message.

A live rollback was not performed because it is not required by the assessment.

## 6. Implementation and Contributions

The project uses established open-source libraries and services, including scikit-learn, FastAPI, Docker, GitHub Actions and the Google Gen AI SDK.

The project-specific contributions include dataset preparation, model training and evaluation, evaluation-based registration, versioned deployment automation, authenticated inference, Gemini integration, PII masking, output validation and automated safety tests.