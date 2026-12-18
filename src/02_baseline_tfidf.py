"""
Phase 2 - Baseline: TF-IDF + logistic regression

Idea: turn each sentence into a vector of numbers (TF-IDF) and train a
linear classifier (logistic regression) to recognise the 3 classes.

  TF-IDF  = for each word (or pair of words) a weight that grows when the word
            appears in the sentence and shrinks when it appears in every sentence
            (common words like "the" count little, "fell" or "rose" count a lot).
  Logistic regression = learns one weight per word and per class;
            the class with the highest score wins.

Steps:
  1. Loads train.csv and test.csv (created by 01_prepare_data.py).
  2. Chooses the hyper-parameters with 5-fold cross-validation on the train set ONLY
     (the test set stays untouched until the end, otherwise the score would be optimistic).
  3. Retrains the best model on the whole train set and evaluates it once on the test set.
  4. Computes macro F1, per-class report, confusion matrix, training and prediction times.
  5. Saves metrics, predictions and the chart in results/.

Usage (from the project folder):
    python src\\02_baseline_tfidf.py
"""

import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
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
    print(f"Train: {len(train)} sentences | Test: {len(test)} sentences")

    # --- 1. Pipeline: text -> TF-IDF -> logistic regression ---------------------
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000)),
    ])

    # --- 2. Hyper-parameters tried with cross-validation on the train set only --
    #  ngram_range: (1,1) = single words; (1,2) = also pairs ("profit rose", "net loss")
    #  min_df: ignore words that appear in fewer than N sentences (noise, typos)
    #  C: how much the model may "trust" the data (high = less regularisation)
    #  class_weight: "balanced" gives more weight to rare classes (negative = 13%)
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
    print(f"\nCross-validation: {n_combos} combinations x 5 folds in {search_seconds:.1f} s")
    print(f"Best hyper-parameters: {search.best_params_}")
    print(f"Macro F1 in cross-validation (mean of 5 folds): {search.best_score_:.3f} "
          f"(std {search.cv_results_['std_test_score'][search.best_index_]:.3f})")

    # --- 3. Retrain the best model on the whole train set (timed) --------------
    model = search.best_estimator_
    t0 = time.perf_counter()
    model.fit(train["sentence"], train["label_name"])
    train_seconds = time.perf_counter() - t0

    # --- 4. Evaluation on the test set (once) ----------------------------------
    t0 = time.perf_counter()
    pred = model.predict(test["sentence"])
    batch_seconds = time.perf_counter() - t0

    # Latency sentence by sentence (like a service that receives one news item at a time)
    single_ms = []
    for s in test["sentence"]:
        t = time.perf_counter()
        model.predict([s])
        single_ms.append((time.perf_counter() - t) * 1000)
    single_ms = np.array(single_ms)

    f1_macro = f1_score(test["label_name"], pred, average="macro")
    accuracy = float((pred == test["label_name"]).mean())
    cm = confusion_matrix(test["label_name"], pred, labels=LABELS)

    print(f"\n=== Results on the TEST set ({len(test)} sentences) ===")
    print(f"Macro F1: {f1_macro:.3f} | Accuracy: {accuracy:.3f}")
    print(classification_report(test["label_name"], pred, labels=LABELS, digits=3))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS))
    print(f"\nTraining time (final model): {train_seconds * 1000:.0f} ms")
    print(f"Prediction of the whole test set in one batch: {batch_seconds * 1000:.1f} ms "
          f"({batch_seconds / len(test) * 1000:.3f} ms/sentence)")
    print(f"Latency one sentence at a time: median {np.median(single_ms):.2f} ms, "
          f"95th percentile {np.percentile(single_ms, 95):.2f} ms")

    # Reference: a "model" that always answers with the most frequent class
    majority = train["label_name"].mode()[0]
    f1_majority = f1_score(test["label_name"], [majority] * len(test), average="macro")
    print(f"\nReference 'always answers {majority}': macro F1 {f1_majority:.3f}, "
          f"accuracy {(test['label_name'] == majority).mean():.3f}")

    # Most indicative words for each class (interpretability)
    vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
    coefs = model.named_steps["clf"].coef_
    classes = list(model.named_steps["clf"].classes_)
    top_terms = {}
    print("\nHighest-weighted terms per class:")
    for i, c in enumerate(classes):
        top = vocab[np.argsort(coefs[i])[::-1][:12]].tolist()
        top_terms[c] = top
        print(f"  {c:<9} {', '.join(top)}")

    # --- 5. Save -----------------------------------------------------------------
    out = test[["sentence", "label_name"]].copy()
    out["pred"] = pred
    out.to_csv(RESULTS_DIR / "baseline_predictions.csv", index=False, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"TF-IDF + Logistic Regression\nF1 macro = {f1_macro:.3f} (test, n={len(test)})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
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
    print(f"\nSaved in {RESULTS_DIR}: baseline_metrics.json, baseline_predictions.csv, "
          f"baseline_confusion_matrix.png")


if __name__ == "__main__":
    main()
