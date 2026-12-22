
from pathlib import Path
import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "registry"
    / "v2"
    / "intent_classifier.joblib"
)

model = joblib.load(MODEL_PATH)

test_messages = [
    "Where is my order?",
    "Can you track my order?",
    "I want to know the status of my shipment.",
    "When will my package arrive?",
    "I would like to know where my order is.",
    "Please cancel my order.",
    "I want to request a refund.",
    "I cannot log into my account.",
]

print("\nCUSTOMER SUPPORT MODEL PREDICTION TEST")
print("=" * 65)

for message in test_messages:

    prediction = model.predict([message])[0]

    probabilities = model.predict_proba([message])[0]

    confidence = max(probabilities)

    print(f"\nMessage: {message}")
    print(f"Predicted intent: {prediction}")
    print(f"Confidence: {confidence:.4f}")
