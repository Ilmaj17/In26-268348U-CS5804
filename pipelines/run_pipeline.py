
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_SCRIPT = PROJECT_ROOT / "ml" / "train_model.py"
EVALUATE_SCRIPT = PROJECT_ROOT / "ml" / "evaluate_model.py"


def run_step(description, command):
    print(f"\n{'=' * 60}")
    print(description)
    print("=" * 60)

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
    )

    if result.returncode != 0:
        print(f"\nPIPELINE FAILED: {description}")
        sys.exit(result.returncode)

    print(f"\nCompleted: {description}")


def main():
    if len(sys.argv) != 2:
        print(
            "Usage: python pipelines/run_pipeline.py <model_version>"
        )
        print("Example: python pipelines/run_pipeline.py v2")
        sys.exit(1)

    version = sys.argv[1]

    if not version.startswith("v") or not version[1:].isdigit():
        print("Invalid version. Use a format such as v2 or v3.")
        sys.exit(1)

    print("CUSTOMER SUPPORT ML PIPELINE")
    print(f"Target model version: {version}")

    # Step 1: Train the model
    run_step(
        "STEP 1: MODEL TRAINING",
        [sys.executable, str(TRAIN_SCRIPT)],
    )

    # Step 2: Evaluate and register the model
    run_step(
        "STEP 2: MODEL EVALUATION AND REGISTRATION",
        [
            sys.executable,
            str(EVALUATE_SCRIPT),
            version,
        ],
    )

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Registered model version: {version}")
    print("=" * 60)


if __name__ == "__main__":
    main()
