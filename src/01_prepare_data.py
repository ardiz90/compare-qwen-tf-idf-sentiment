"""
Phase 1 - Data preparation (Financial PhraseBank, sentences_allagree)

What this script does, in order:
  1. Downloads the authors' original ZIP file from Hugging Face (Malo et al., 2014).
     Note: `load_dataset("takala/financial_phrasebank", ...)` no longer works with recent
     versions of the `datasets` library (the repository relies on a loading script,
     which is no longer supported). We therefore read the source file directly.
  2. Reads Sentences_AllAgree.txt (format "sentence@label", latin-1 encoding).
  3. Checks for and removes duplicate sentences (so the same sentence cannot end up in both train and test).
  4. Prints descriptive statistics: number of sentences, class distribution, sentence length.
  5. Splits the data into train (80%) and test (20%), stratified and reproducible (fixed seed).
  6. Saves everything to data/ as CSV, plus a JSON file with metadata for reproducibility.

Usage (from the project folder, with the virtual environment):
    python src\\01_prepare_data.py
"""

import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import huggingface_hub
import pandas as pd
import sklearn
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

# --- Parameters ---------------------------------------------------------------
SEED = 42          # random seed: with the same seed the split is always identical
TEST_SIZE = 0.20   # 20% of the sentences go to the test set
REPO_ID = "takala/financial_phrasebank"
ZIP_IN_REPO = "data/FinancialPhraseBank-v1.0.zip"
TXT_IN_ZIP = "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt"  # only sentences with unanimous agreement

# data/ folder next to src/ (works whichever folder you run the script from)
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Same order used by Hugging Face: 0 = negative, 1 = neutral, 2 = positive
LABEL_NAMES = ["negative", "neutral", "positive"]


def load_phrasebank():
    """Downloads the original ZIP and returns a DataFrame with sentence, numeric label and label name."""
    # The ZIP goes to the Hugging Face cache (~/.cache/huggingface), not into the project
    zip_path = hf_hub_download(REPO_ID, ZIP_IN_REPO, repo_type="dataset")
    with zipfile.ZipFile(zip_path) as z:
        text = z.read(TXT_IN_ZIP).decode("latin-1")  # the file is not UTF-8

    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        sentence, label_name = line.rsplit("@", 1)  # rsplit: the sentence itself may contain "@"
        rows.append({"sentence": sentence.strip(), "label_name": label_name.strip()})

    df = pd.DataFrame(rows)
    unknown = set(df["label_name"]) - set(LABEL_NAMES)
    if unknown:
        raise ValueError(f"Unexpected labels in the file: {unknown}")
    df["label"] = df["label_name"].map({n: i for i, n in enumerate(LABEL_NAMES)})
    return df, LABEL_NAMES, f"{REPO_ID}/{ZIP_IN_REPO}"


def remove_duplicates(df):
    """Removes repeated sentences. If a sentence appears with different labels, drops it entirely."""
    n_before = len(df)
    labels_per_sentence = df.groupby("sentence")["label"].nunique()
    conflicting = labels_per_sentence[labels_per_sentence > 1].index
    df = df[~df["sentence"].isin(conflicting)]
    df = df.drop_duplicates(subset="sentence", keep="first").reset_index(drop=True)
    print(f"Duplicates: {n_before - len(df)} rows removed "
          f"({len(conflicting)} sentences with conflicting labels). {len(df)} sentences left.")
    return df


def describe(df, title):
    """Prints the class distribution and sentence length."""
    print(f"\n=== {title} ({len(df)} sentences) ===")
    counts = df["label_name"].value_counts()
    for name, n in counts.items():
        print(f"  {name:<9} {n:>5}  ({n / len(df):.1%})")
    n_words = df["sentence"].str.split().str.len()
    print(f"  Length (words): mean {n_words.mean():.1f}, "
          f"median {n_words.median():.0f}, max {n_words.max()}")


def main():
    print(f"Python {sys.version.split()[0]} | huggingface_hub {huggingface_hub.__version__} | "
          f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}\n")

    df, label_names, source = load_phrasebank()
    print(f"Loaded {len(df)} sentences (source: {source}). Classes: {label_names}")

    df = remove_duplicates(df)
    describe(df, "Full dataset")

    print("\n=== Examples (2 per class) ===")
    for name in label_names:
        for s in df.loc[df["label_name"] == name, "sentence"].head(2):
            print(f"  [{name}] {s}")

    # Stratified split: train and test keep the same class proportions
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED
    )
    describe(train_df, "Train")
    describe(test_df, "Test")

    # Save
    cols = ["sentence", "label", "label_name"]
    df[cols].to_csv(DATA_DIR / "phrasebank_allagree.csv", index=False, encoding="utf-8")
    train_df[cols].to_csv(DATA_DIR / "train.csv", index=False, encoding="utf-8")
    test_df[cols].to_csv(DATA_DIR / "test.csv", index=False, encoding="utf-8")

    metadata = {
        "source": source,
        "file": TXT_IN_ZIP,
        "label_names": label_names,
        "n_total_after_dedup": len(df),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_size": TEST_SIZE,
        "seed": SEED,
        "huggingface_hub_version": huggingface_hub.__version__,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(DATA_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nFiles saved in: {DATA_DIR}")
    print("  phrasebank_allagree.csv, train.csv, test.csv, metadata.json")


if __name__ == "__main__":
    main()
