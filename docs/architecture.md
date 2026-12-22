# Architecture (planned)

```mermaid
flowchart TD
    A[Customer support ticket] --> B[FastAPI application]
    B --> C[Bearer-token authentication]
    C --> D[Custom ML classifier]
    D --> E[Intent and category]
    E --> F[PII redaction]
    F --> G[Managed Gemini API]
    G --> H[Output schema and safety validation]
    H --> I[Human support agent review]
    J[Public Bitext dataset] --> K[GitHub Actions training pipeline]
    K --> L[Evaluation gate]
    L -->|Pass| M[Versioned model registry]
    L -->|Fail| N[Block registration and deployment]
    M --> O[Separate deployment workflow]
    O --> P[Render Web Service]
```

This diagram describes the target design, not a claim that all components have already been deployed.
