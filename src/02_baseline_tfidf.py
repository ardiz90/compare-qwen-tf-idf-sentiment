"""
Fase 2 - Baseline: TF-IDF + Regressione logistica

Idea: trasformare ogni frase in un vettore di numeri (TF-IDF) e addestrare un
classificatore lineare (regressione logistica) a riconoscere le 3 classi.

  TF-IDF  = per ogni parola (o coppia di parole) un peso che cresce se la parola
            compare nella frase e diminuisce se compare in tutte le frasi
            (parole comuni come "the" contano poco, "fell" o "rose" contano molto).
  Regressione logistica = impara un peso per ogni parola e per ogni classe;
            la classe con il punteggio piu' alto vince.

Passaggi:
  1. Carica train.csv e test.csv (creati da 01_prepare_data.py).
  2. Sceglie gli iperparametri con cross-validation a 5 fold SOLO sul train
     (il test resta intoccato fino alla fine: altrimenti il punteggio sarebbe ottimista).
  3. Riaddestra il modello migliore su tutto il train e lo valuta una sola volta sul test.
  4. Calcola F1 macro, report per classe, matrice di confusione, tempi di addestramento e di previsione.
  5. Salva risultati, previsioni e grafico in results/.

Uso (dalla cartella del progetto):
    python src\\02_baseline_tfidf.py
"""

import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # salva i grafici su file senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

SEED = 42
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
LABELS = ["negative", "neutral", "positive"]


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    print(f"Train: {len(train)} frasi | Test: {len(test)} frasi")

    # --- 1. Pipeline: testo -> TF-IDF -> regressione logistica -----------------
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000)),
    ])

    # --- 2. Iperparametri provati con cross-validation sul solo train ----------
    #  ngram_range: (1,1) = parole singole; (1,2) = anche coppie ("profit rose", "net loss")
    #  min_df: ignora parole che compaiono in meno di N frasi (rumore, refusi)
    #  C: quanto il modello puo' "fidarsi" dei dati (alto = meno regolarizzazione)
    #  class_weight: "balanced" da' piu' peso alle classi rare (negative = 13%)
    param_grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [1, 2],
        "clf__C": [0.3, 1, 3, 10, 30],
        "clf__class_weight": [None, "balanced"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe, param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)

    t0 = time.perf_counter()
    search.fit(train["sentence"], train["label_name"])
    search_seconds = time.perf_counter() - t0
    n_combos = len(search.cv_results_["params"])
    print(f"\nCross-validation: {n_combos} combinazioni x 5 fold in {search_seconds:.1f} s")
    print(f"Migliori iperparametri: {search.best_params_}")
    print(f"F1 macro in cross-validation (media 5 fold): {search.best_score_:.3f} "
          f"(dev. std {search.cv_results_['std_test_score'][search.best_index_]:.3f})")

    # --- 3. Riaddestra il migliore su tutto il train (tempo misurato) ----------
    model = search.best_estimator_
    t0 = time.perf_counter()
    model.fit(train["sentence"], train["label_name"])
    train_seconds = time.perf_counter() - t0

    # --- 4. Valutazione sul test (una sola volta) -------------------------------
    t0 = time.perf_counter()
    pred = model.predict(test["sentence"])
    batch_seconds = time.perf_counter() - t0

    # Latenza frase per frase (come in un servizio che riceve una notizia alla volta)
    single_ms = []
    for s in test["sentence"]:
        t = time.perf_counter()
        model.predict([s])
        single_ms.append((time.perf_counter() - t) * 1000)
    single_ms = np.array(single_ms)

    f1_macro = f1_score(test["label_name"], pred, average="macro")
    accuracy = float((pred == test["label_name"]).mean())
    cm = confusion_matrix(test["label_name"], pred, labels=LABELS)

    print(f"\n=== Risultati sul TEST ({len(test)} frasi) ===")
    print(f"F1 macro: {f1_macro:.3f} | Accuracy: {accuracy:.3f}")
    print(classification_report(test["label_name"], pred, labels=LABELS, digits=3))
    print("Matrice di confusione (righe = vero, colonne = previsto):")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS))
    print(f"\nTempo di addestramento (modello finale): {train_seconds * 1000:.0f} ms")
    print(f"Previsione dell'intero test in blocco: {batch_seconds * 1000:.1f} ms "
          f"({batch_seconds / len(test) * 1000:.3f} ms/frase)")
    print(f"Latenza una frase alla volta: mediana {np.median(single_ms):.2f} ms, "
          f"95-esimo percentile {np.percentile(single_ms, 95):.2f} ms")

    # Riferimento: un "modello" che risponde sempre con la classe piu' frequente
    majority = train["label_name"].mode()[0]
    f1_majority = f1_score(test["label_name"], [majority] * len(test), average="macro")
    print(f"\nRiferimento 'risponde sempre {majority}': F1 macro {f1_majority:.3f}, "
          f"accuracy {(test['label_name'] == majority).mean():.3f}")

    # Parole piu' indicative per ogni classe (interpretabilita')
    vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
    coefs = model.named_steps["clf"].coef_
    classes = list(model.named_steps["clf"].classes_)
    top_terms = {}
    print("\nTermini con peso piu' alto per classe:")
    for i, c in enumerate(classes):
        top = vocab[np.argsort(coefs[i])[::-1][:12]].tolist()
        top_terms[c] = top
        print(f"  {c:<9} {', '.join(top)}")

    # --- 5. Salvataggio ---------------------------------------------------------
    out = test[["sentence", "label_name"]].copy()
    out["pred"] = pred
    out.to_csv(RESULTS_DIR / "baseline_predictions.csv", index=False, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"TF-IDF + Logistic Regression\nF1 macro = {f1_macro:.3f} (test, n={len(test)})")
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Vero")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "baseline_confusion_matrix.png", dpi=150)

    metrics = {
        "model": "TF-IDF + LogisticRegression",
        "best_params": {k: (list(v) if isinstance(v, tuple) else v)
                        for k, v in search.best_params_.items()},
        "cv_f1_macro_mean": round(search.best_score_, 4),
        "cv_f1_macro_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
        "test_f1_macro": round(f1_macro, 4),
        "test_accuracy": round(accuracy, 4),
        "test_f1_per_class": {c: round(v, 4) for c, v in zip(
            LABELS, f1_score(test["label_name"], pred, labels=LABELS, average=None))},
        "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
        "train_seconds": round(train_seconds, 4),
        "latency_single_ms_median": round(float(np.median(single_ms)), 3),
        "latency_single_ms_p95": round(float(np.percentile(single_ms, 95)), 3),
        "latency_batch_ms_per_sentence": round(batch_seconds / len(test) * 1000, 4),
        "majority_baseline_f1_macro": round(f1_majority, 4),
        "top_terms": top_terms,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "platform": platform.platform()},
    }
    with open(RESULTS_DIR / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSalvati in {RESULTS_DIR}: baseline_metrics.json, baseline_predictions.csv, "
          f"baseline_confusion_matrix.png")


if __name__ == "__main__":
    main()
