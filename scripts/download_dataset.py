"""Download the Bitext dataset from Hugging Face into data/raw/."""
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

def main():
    print(f"Loading {DATASET_ID} ...")
    dataset = load_dataset(DATASET_ID, split="train")
    output_file = OUT / "bitext_customer_support.csv"
    dataset.to_csv(str(output_file), index=False)
    print(f"Saved {len(dataset):,} rows to {output_file}")
    print("Columns:", dataset.column_names)
    print("Review the dataset card and CDLA-Sharing-1.0 licence before redistribution.")

if __name__ == "__main__":
    main()
