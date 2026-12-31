
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACT_DIR = PROJECT_ROOT / "ml" / "artifacts"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # 1. Find the downloaded dataset
    csv_files = list(RAW_DATA_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV dataset found in {RAW_DATA_DIR}"
        )

    dataset_path = csv_files[0]
    print(f"Loading dataset: {dataset_path}")

    df = pd.read_csv(dataset_path)

    # 2. Check required columns
    required_columns = ["instruction", "intent"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    # 3. Clean the relevant data
    df = df[required_columns].dropna()
    df["instruction"] = df["instruction"].astype(str).str.strip()
    df["intent"] = df["intent"].astype(str).str.strip()
    df = df[
        (df["instruction"] != "") &
        (df["intent"] != "")
    ]

    # Remove duplicate message-label pairs
    df = df.drop_duplicates(
        subset=["instruction", "intent"]
    )

    # Load additional natural-language training examples
    augmentation_path = (
        PROJECT_ROOT / "data" / "augmentation_train.csv"
    )

    if augmentation_path.exists():

        augmentation_df = pd.read_csv(augmentation_path)

        augmentation_df = augmentation_df[
            ["instruction", "intent"]
        ].dropna()

        # Combine original and additional training data
        df = pd.concat(
            [df, augmentation_df],
            ignore_index=True
        )

        df = df.drop_duplicates(
            subset=["instruction", "intent"]
        )

        print(
            f"Additional training examples: "
            f"{len(augmentation_df)}"
        )

    print(f"Total training dataset records: {len(df)}")

    print(f"Usable records: {len(df)}")
    print(f"Number of intents: {df['intent'].nunique()}")

    # 4. Split into training (70%), validation (15%),
    #    and test (15%) datasets.
    X = df["instruction"]
    y = df["intent"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )

    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")
    print(f"Test records: {len(X_test)}")

    # 5. Create the ML pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=30000,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    # 6. Train the model
    print("\nTraining model...")
    model.fit(X_train, y_train)

    # 7. Evaluate on validation data
    val_predictions = model.predict(X_val)

    validation_metrics = {
        "accuracy": accuracy_score(y_val, val_predictions),
        "macro_f1": f1_score(
            y_val, val_predictions, average="macro"
        ),
        "weighted_f1": f1_score(
            y_val, val_predictions, average="weighted"
        ),
    }

    print("\nValidation results:")
    print(json.dumps(validation_metrics, indent=4))

    # 8. Evaluate on the held-out test data
    test_predictions = model.predict(X_test)

    test_metrics = {
        "accuracy": accuracy_score(y_test, test_predictions),
        "macro_f1": f1_score(
            y_test, test_predictions, average="macro"
        ),
        "weighted_f1": f1_score(
            y_test, test_predictions, average="weighted"
        ),
    }

    print("\nTest results:")
    print(json.dumps(test_metrics, indent=4))

    print("\nDetailed test classification report:")
    print(
        classification_report(
            y_test,
            test_predictions,
            zero_division=0,
        )
    )

    # 9. Save the trained model and evaluation results
    model_path = ARTIFACT_DIR / "intent_classifier.joblib"
    metrics_path = ARTIFACT_DIR / "evaluation_metrics.json"

    joblib.dump(model, model_path)

    results = {
        "model": "TF-IDF + Logistic Regression",
        "dataset": dataset_path.name,
        "validation": {
            key: float(value)
            for key, value in validation_metrics.items()
        },
        "test": {
            key: float(value)
            for key, value in test_metrics.items()
        },
    }

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nModel saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
