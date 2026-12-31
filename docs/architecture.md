# System Architecture

```mermaid

flowchart TD
    A[Customer Support Client] --> B[Render Hosted FastAPI Application]
    B --> C[X-API-Key Authentication]

    C --> D{API Endpoint}

    D -->|POST /predict| E[TF-IDF + Logistic Regression]
    E --> F[Predicted Intent and Confidence]

    D -->|POST /generate-response| G[PII Masking]
    G --> H[Google Gemini Managed API]
    H --> I[Output Validation and Safety Checks]
    I --> J[Generated Support Response]

    H -->|Service Failure| K[Safe HTTP 503 Response]

    L[Public Bitext Dataset] --> M[GitHub Actions Training Pipeline]
    M --> N[Model Evaluation]
    N --> O{Evaluation Gate}
    O -->|Pass| P[Approved Versioned Model Artifact]
    O -->|Fail| Q[Reject Model Registration]

    P --> R[Separate Deployment Workflow]
    R --> S[Approval and Checksum Verification]
    S --> T[Docker Image in GHCR]
    T --> B
```

This diagram represents the implemented system architecture, including the cloud-based ML training and deployment pipeline, authenticated inference API, and managed Gemini integration.