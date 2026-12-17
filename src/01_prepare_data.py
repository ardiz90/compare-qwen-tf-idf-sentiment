"""
Fase 1 - Preparazione dei dati (Financial PhraseBank, sentences_allagree)

Cosa fa questo script, in ordine:
  1. Scarica da Hugging Face il file ZIP originale degli autori (Malo et al., 2014).
     Nota: `load_dataset("takala/financial_phrasebank", ...)` non funziona piu' con le
     versioni recenti della libreria `datasets` (il repository usa uno script di
     caricamento, non piu' supportato). Leggiamo quindi direttamente il file sorgente.
  2. Legge Sentences_AllAgree.txt (formato "frase@etichetta", codifica latin-1).
  3. Controlla e rimuove le frasi duplicate (evita che la stessa frase finisca sia nel train sia nel test).
  4. Stampa statistiche descrittive: numero di frasi, distribuzione delle classi, lunghezza delle frasi.
  5. Divide i dati in train (80%) e test (20%) in modo stratificato e riproducibile (seed fisso).
  6. Salva tutto in data/ come CSV, piu' un file JSON con i metadati per la riproducibilita'.

Uso (dalla cartella del progetto, con l'ambiente conda attivo):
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

# --- Parametri ----------------------------------------------------------------
SEED = 42          # seme casuale: con lo stesso seed lo split e' sempre identico
TEST_SIZE = 0.20   # 20% delle frasi va nel test set
REPO_ID = "takala/financial_phrasebank"
ZIP_IN_REPO = "data/FinancialPhraseBank-v1.0.zip"
TXT_IN_ZIP = "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt"  # solo frasi con accordo unanime

# Cartella data/ accanto a src/ (funziona da qualunque cartella lanci lo script)
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Stesso ordine usato da Hugging Face: 0 = negative, 1 = neutral, 2 = positive
LABEL_NAMES = ["negative", "neutral", "positive"]


def load_phrasebank():
    """Scarica lo ZIP originale e restituisce un DataFrame con frase, etichetta numerica e nome."""
    # Lo ZIP finisce nella cache di Hugging Face (~/.cache/huggingface), non nel progetto
    zip_path = hf_hub_download(REPO_ID, ZIP_IN_REPO, repo_type="dataset")
    with zipfile.ZipFile(zip_path) as z:
        text = z.read(TXT_IN_ZIP).decode("latin-1")  # il file non e' UTF-8

    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        sentence, label_name = line.rsplit("@", 1)  # rsplit: la frase stessa puo' contenere "@"
        rows.append({"sentence": sentence.strip(), "label_name": label_name.strip()})

    df = pd.DataFrame(rows)
    unknown = set(df["label_name"]) - set(LABEL_NAMES)
    if unknown:
        raise ValueError(f"Etichette inattese nel file: {unknown}")
    df["label"] = df["label_name"].map({n: i for i, n in enumerate(LABEL_NAMES)})
    return df, LABEL_NAMES, f"{REPO_ID}/{ZIP_IN_REPO}"


def remove_duplicates(df):
    """Rimuove le frasi ripetute. Se una frase compare con etichette diverse, la scarta del tutto."""
    n_before = len(df)
    labels_per_sentence = df.groupby("sentence")["label"].nunique()
    conflicting = labels_per_sentence[labels_per_sentence > 1].index
    df = df[~df["sentence"].isin(conflicting)]
    df = df.drop_duplicates(subset="sentence", keep="first").reset_index(drop=True)
    print(f"Duplicati: {n_before - len(df)} righe rimosse "
          f"({len(conflicting)} frasi con etichette in conflitto). Restano {len(df)} frasi.")
    return df


def describe(df, title):
    """Stampa distribuzione delle classi e lunghezza delle frasi."""
    print(f"\n=== {title} ({len(df)} frasi) ===")
    counts = df["label_name"].value_counts()
    for name, n in counts.items():
        print(f"  {name:<9} {n:>5}  ({n / len(df):.1%})")
    n_words = df["sentence"].str.split().str.len()
    print(f"  Lunghezza (parole): media {n_words.mean():.1f}, "
          f"mediana {n_words.median():.0f}, max {n_words.max()}")


def main():
    print(f"Python {sys.version.split()[0]} | huggingface_hub {huggingface_hub.__version__} | "
          f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}\n")

    df, label_names, source = load_phrasebank()
    print(f"Caricate {len(df)} frasi (fonte: {source}). Classi: {label_names}")

    df = remove_duplicates(df)
    describe(df, "Dataset completo")

    print("\n=== Esempi (2 per classe) ===")
    for name in label_names:
        for s in df.loc[df["label_name"] == name, "sentence"].head(2):
            print(f"  [{name}] {s}")

    # Split stratificato: train e test mantengono le stesse proporzioni di classi
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED
    )
    describe(train_df, "Train")
    describe(test_df, "Test")

    # Salvataggio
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

    print(f"\nFile salvati in: {DATA_DIR}")
    print("  phrasebank_allagree.csv, train.csv, test.csv, metadata.json")


if __name__ == "__main__":
    main()
