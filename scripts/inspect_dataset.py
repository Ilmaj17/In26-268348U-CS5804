"""Basic dataset quality and distribution report."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "raw" / "bitext_customer_support.csv"

def main():
    if not DATA_FILE.exists():
        raise SystemExit("Dataset not found. Run: python scripts/download_dataset.py")
    df = pd.read_csv(DATA_FILE)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")
    print("\nMissing values:")
    print(df.isna().sum().to_string())
    for col in ("category", "intent"):
        if col in df.columns:
            print(f"\n{col} distribution:")
            print(df[col].value_counts(dropna=False).to_string())

if __name__ == "__main__":
    main()
