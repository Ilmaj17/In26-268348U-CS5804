
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

csv_files = list(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("Dataset CSV not found.")

df = pd.read_csv(csv_files[0])

# Intents we want to investigate
target_intents = [
    "track_order",
    "track_refund",
    "delivery_period",
    "recover_password",
    "delete_account",
]

print("\nDATASET DIAGNOSTICS")
print("=" * 70)

for intent in target_intents:

    subset = df[df["intent"] == intent]

    print(f"\nINTENT: {intent}")
    print(f"Number of records: {len(subset)}")
    print("-" * 70)

    for _, row in subset.head(10).iterrows():
        print(f"Customer message: {row['instruction']}")
        print()

print("\nDIAGNOSTICS COMPLETED")
