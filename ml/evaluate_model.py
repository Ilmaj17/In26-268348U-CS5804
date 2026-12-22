
from pathlib import Path
import json
import shutil
import sys
import hashlib
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parent.parent

ARTIFACT_DIR = PROJECT_ROOT / "ml" / "artifacts"
REGISTRY_DIR = PROJECT_ROOT / "ml" / "registry"

MODEL_PATH = ARTIFACT_DIR / "intent_classifier.joblib"
METRICS_PATH = ARTIFACT_DIR / "evaluation_metrics.json"

# Initial project release thresholds
THRESHOLDS = {
    "accuracy": 0.85,
    "macro_f1": 0.80,
    "weighted_f1": 0.85,
}


def calculate_sha256(file_path):
    """Calculate the SHA-256 hash of a model file."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():
    # 1. Check whether required files exist
    if not MODEL_PATH.exists():
        print("FAILED: Trained model artifact not found.")
        sys.exit(1)

    if not METRICS_PATH.exists():
        print("FAILED: Evaluation metrics not found.")
        sys.exit(1)

    # 2. Load evaluation metrics
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        results = json.load(file)

    validation_metrics = results["validation"]

    print("\nMODEL EVALUATION GATE")
    print("---------------------")

    # 3. Check each release criterion
    all_passed = True

    for metric, threshold in THRESHOLDS.items():
        score = validation_metrics[metric]
        passed = score >= threshold

        print(
            f"{metric}: {score:.4f} "
            f"(required: {threshold:.2f}) "
            f"-> {'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            all_passed = False

    # 4. Stop registration if any criterion fails
    if not all_passed:
        print("\nMODEL REJECTED: Evaluation gate failed.")
        sys.exit(1)

    # 5. Register the approved model
    # version = "v1"
    version = sys.argv[1] if len(sys.argv) > 1 else "v1"
    version_dir = REGISTRY_DIR / version

    if version_dir.exists():
        print(
            f"\nRegistration blocked: {version} already exists. "
            "Use a new model version."
        )
        sys.exit(1)

    version_dir.mkdir(parents=True, exist_ok=False)

    registered_model_path = version_dir / "intent_classifier.joblib"
    registered_metrics_path = version_dir / "evaluation_metrics.json"

    shutil.copy2(MODEL_PATH, registered_model_path)
    shutil.copy2(METRICS_PATH, registered_metrics_path)

    metadata = {
        "model_name": "customer-support-intent-classifier",
        "version": version,
        "algorithm": "TF-IDF + Logistic Regression",
        "status": "APPROVED",
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "release_thresholds": THRESHOLDS,
        "validation_metrics": validation_metrics,
        "model_sha256": calculate_sha256(registered_model_path),
        "artifact": "intent_classifier.joblib",
    }

    metadata_path = version_dir / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nMODEL APPROVED AND REGISTERED")
    print(f"Version: {version}")
    print(f"Registry location: {version_dir}")


if __name__ == "__main__":
    main()
