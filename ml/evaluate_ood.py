from pathlib import Path
import os

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# MODEL_PATH = (
#     PROJECT_ROOT
#     / "ml"
#     / "registry"
#     / "v2"
#     / "intent_classifier.joblib"
# )

MODEL_VERSION = os.getenv("MODEL_VERSION", "v2")

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "registry"
    / MODEL_VERSION
    / "intent_classifier.joblib"
)

TEST_PATH = PROJECT_ROOT / "data" / "ood_test.csv"


def main():

    print("\nOUT-OF-DISTRIBUTION MODEL EVALUATION")
    print("=" * 65)

    # Load approved model
    model = joblib.load(MODEL_PATH)

    # Load independent evaluation data
    df = pd.read_csv(TEST_PATH)

    X = df["message"]
    y_true = df["expected_intent"]

    # Predict intents
    y_pred = model.predict(X)

    probabilities = model.predict_proba(X)
    confidences = probabilities.max(axis=1)

    # Display individual predictions
    for message, actual, predicted, confidence in zip(
        X, y_true, y_pred, confidences
    ):

        result = "CORRECT" if actual == predicted else "INCORRECT"

        print(f"\nMessage: {message}")
        print(f"Expected: {actual}")
        print(f"Predicted: {predicted}")
        print(f"Confidence: {confidence:.4f}")
        print(f"Result: {result}")

    # Overall evaluation
    accuracy = accuracy_score(y_true, y_pred)

    # macro_f1 = f1_score(
    #     y_true,
    #     y_pred,
    #     average="macro",
    #     zero_division=0,
    # )

    ood_labels = sorted(y_true.unique())

    print(f"Accuracy: {accuracy:.4f}")

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=ood_labels,
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 65)
    print("OOD EVALUATION RESULTS")
    print("=" * 65)

    print(f"Accuracy: {accuracy:.4f}")
    # print(f"Macro F1: {macro_f1:.4f}")
    print(f"Macro F1 (4 target intents): {macro_f1:.4f}")

    # print("\nClassification Report:")
    # print(
    #     classification_report(
    #         y_true,
    #         y_pred,
    #         zero_division=0,
    #     )
    # )
    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=ood_labels,
            target_names=ood_labels,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=sorted(y_true.unique()),
        )
    )


if __name__ == "__main__":
    main()
