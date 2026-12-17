"""
Phase 3 - Qwen as a zero-shot sentiment classifier (local, via Ollama)

Zero-shot = the model receives NO training examples: only an instruction that
describes the task. It is evaluated on exactly the same 452 test sentences as the
TF-IDF baseline, so the comparison is fair.

What this script does, for each model (default: qwen3.5:2b and qwen3.5:4b):
  1. Unloads any other model from GPU memory, so measurements are not polluted.
  2. Loads the model with a small context (num_ctx=1024): our prompts are ~150 tokens,
     and the default 4096 overflowed the 6 GB of VRAM into shared system RAM.
  3. Warm-up: 3 calls on TRAIN sentences (excluded from the timings).
  4. Records how much of the model sits in VRAM (ollama ps).
  5. Classifies every test sentence, one at a time, forcing the output to be
     JSON {"sentiment": "negative" | "neutral" | "positive"} (structured output),
     temperature 0 (deterministic), "thinking" disabled.
  6. Measures per-sentence latency, tokens, GPU power (nvidia-smi) -> energy -> cost.
  7. Saves predictions, metrics and a confusion matrix in results/.
At the end it writes results/comparison.csv with the baseline next to the Qwen models.

Usage (Ollama must be running):
    python src\\03_qwen_zero_shot.py                       # full run
    python src\\03_qwen_zero_shot.py --limit 20            # quick test on 20 sentences
    python src\\03_qwen_zero_shot.py --models qwen3.5:4b   # a single model
"""

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ollama
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)

SEED = 42
LABELS = ["negative", "neutral", "positive"]
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# The instruction mirrors the annotation guideline of Financial PhraseBank
# (Malo et al., 2014): annotators judged each sentence from an investor's viewpoint.
SYSTEM_PROMPT = (
    "You are a financial analyst. Classify the sentiment of a sentence taken from "
    "financial news, from the point of view of an investor in the company mentioned.\n"
    "- positive: the information is likely to have a positive effect on the stock price "
    "(e.g. growing sales or profit, falling costs, new contracts).\n"
    "- negative: the information is likely to have a negative effect on the stock price "
    "(e.g. falling sales, losses, layoffs, lower guidance).\n"
    "- neutral: the information has no clear positive or negative effect.\n"
    'Answer only with JSON: {"sentiment": "negative" | "neutral" | "positive"}.'
)

# JSON schema: Ollama constrains generation so that only these three values are possible
SCHEMA = {
    "type": "object",
    "properties": {"sentiment": {"type": "string", "enum": LABELS}},
    "required": ["sentiment"],
}


class Tee:
    """Prints to the screen and, at the same time, to a log file."""
    def __init__(self, path):
        self.file = open(path, "a", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


class GpuMonitor:
    """Samples GPU power, memory and utilisation once per second with nvidia-smi."""
    def __init__(self):
        self.samples = []  # (seconds, watts, MiB used, % utilisation)
        self.proc = None

    def start(self):
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=power.draw,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits", "-lms", "1000"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except FileNotFoundError:
            print("[!] nvidia-smi not found: energy will not be measured.")
            return
        t0 = time.perf_counter()

        def read():
            for line in self.proc.stdout:
                try:
                    w, mem, util = (float(x) for x in line.strip().split(","))
                    self.samples.append((time.perf_counter() - t0, w, mem, util))
                except ValueError:
                    pass  # e.g. "[N/A]"
        threading.Thread(target=read, daemon=True).start()

    def stop(self):
        if self.proc:
            self.proc.terminate()
        if not self.samples:
            return {}
        arr = np.array(self.samples)
        return {"gpu_power_w_mean": round(float(arr[:, 1].mean()), 1),
                "gpu_mem_used_mib_max": int(arr[:, 2].max()),
                "gpu_util_pct_mean": round(float(arr[:, 3].mean()), 1),
                "gpu_samples": len(arr)}


def ollama_version():
    try:
        with urllib.request.urlopen("http://localhost:11434/api/version", timeout=5) as r:
            return json.load(r).get("version")
    except Exception:
        return None


def unload_all(client):
    for m in client.ps().models:
        client.generate(model=m.model, prompt="", keep_alive=0)
    time.sleep(1)


def classify(client, model, sentence, num_ctx):
    t0 = time.perf_counter()
    r = client.chat(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": f"Sentence: {sentence}"}],
        format=SCHEMA,
        think=False,
        options={"temperature": 0, "seed": SEED, "num_ctx": num_ctx, "num_predict": 32},
        keep_alive="10m",
    )
    wall_ms = (time.perf_counter() - t0) * 1000
    raw = r.message.content
    try:
        pred = json.loads(raw).get("sentiment", "invalid")
    except (json.JSONDecodeError, AttributeError):
        pred = "invalid"
    if pred not in LABELS:
        pred = "invalid"
    ns = 1e6  # Ollama reports nanoseconds -> milliseconds
    return {"pred": pred, "raw": raw, "wall_ms": wall_ms,
            "load_ms": (r.load_duration or 0) / ns,
            "prompt_tokens": r.prompt_eval_count or 0,
            "prompt_eval_ms": (r.prompt_eval_duration or 0) / ns,
            "output_tokens": r.eval_count or 0,
            "eval_ms": (r.eval_duration or 0) / ns}


def run_model(client, model, test, warmup_sentences, args):
    tag = model.replace(":", "_")
    print(f"\n{'=' * 70}\nModel: {model}\n{'=' * 70}")
    unload_all(client)

    # Load + warm-up (not measured as test latency)
    t0 = time.perf_counter()
    first = classify(client, model, warmup_sentences[0], args.num_ctx)
    load_wall_s = time.perf_counter() - t0
    for s in warmup_sentences[1:]:
        classify(client, model, s, args.num_ctx)
    print(f"Load + first call: {load_wall_s:.1f} s (model load {first['load_ms'] / 1000:.1f} s)")

    info = next((m for m in client.ps().models if m.model.startswith(model)), None)
    mem = {}
    if info:
        mem = {"ollama_size_gb": round(info.size / 1e9, 2),
               "ollama_size_vram_gb": round(info.size_vram / 1e9, 2),
               "vram_fraction": round(info.size_vram / info.size, 3) if info.size else None,
               "context_length": info.context_length}
        print(f"Memory: {mem['ollama_size_gb']} GB total, {mem['ollama_size_vram_gb']} GB in VRAM "
              f"({mem['vram_fraction']:.0%}), context {mem['context_length']}")

    monitor = GpuMonitor()
    monitor.start()
    rows = []
    t_start = time.perf_counter()
    for i, s in enumerate(test["sentence"], 1):
        rows.append(classify(client, model, s, args.num_ctx))
        if i % 50 == 0 or i == len(test):
            done = time.perf_counter() - t_start
            print(f"  {i}/{len(test)} sentences, {done:.0f} s elapsed, "
                  f"{done / i * 1000:.0f} ms/sentence")
    total_s = time.perf_counter() - t_start
    gpu = monitor.stop()

    res = pd.DataFrame(rows)
    out = test[["sentence", "label_name"]].reset_index(drop=True).join(res)
    out.to_csv(RESULTS_DIR / f"{tag}_predictions.csv", index=False, encoding="utf-8")

    y, p = out["label_name"], out["pred"]
    f1_macro = f1_score(y, p, labels=LABELS, average="macro")
    acc = float((y == p).mean())
    cm = confusion_matrix(y, p, labels=LABELS)
    n_invalid = int((p == "invalid").sum())
    lat = res["wall_ms"].to_numpy()

    print(f"\nF1 macro: {f1_macro:.3f} | Accuracy: {acc:.3f} | invalid answers: {n_invalid}")
    print(classification_report(y, p, labels=LABELS, digits=3, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS))
    print(f"Latency per sentence: median {np.median(lat):.0f} ms, p95 {np.percentile(lat, 95):.0f} ms "
          f"| total {total_s:.0f} s for {len(test)} sentences")

    energy = {}
    if gpu:
        kwh = gpu["gpu_power_w_mean"] * total_s / 3.6e6
        per_1000 = kwh / len(test) * 1000
        energy = {**gpu, "gpu_energy_kwh": round(kwh, 6),
                  "gpu_energy_kwh_per_1000_sentences": round(per_1000, 6),
                  "electricity_eur_per_kwh_assumed": args.price_eur_kwh,
                  "cost_eur_per_1000_sentences": round(per_1000 * args.price_eur_kwh, 6)}
        print(f"GPU: {gpu['gpu_power_w_mean']} W on average -> {per_1000 * 1000:.2f} Wh per 1000 "
              f"sentences (~EUR {per_1000 * args.price_eur_kwh:.4f} at {args.price_eur_kwh} EUR/kWh)")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Oranges", colorbar=False)
    ax.set_title(f"{model} zero-shot\nF1 macro = {f1_macro:.3f} (test, n={len(test)})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{tag}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    metrics = {
        "model": model, "n_test": len(test), "num_ctx": args.num_ctx,
        "test_f1_macro": round(f1_macro, 4), "test_accuracy": round(acc, 4),
        "test_f1_per_class": {c: round(v, 4) for c, v in zip(
            LABELS, f1_score(y, p, labels=LABELS, average=None, zero_division=0))},
        "n_invalid": n_invalid,
        "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
        "latency_ms_median": round(float(np.median(lat)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_mean": round(float(lat.mean()), 1),
        "total_seconds": round(total_s, 1),
        "load_plus_first_call_seconds": round(load_wall_s, 1),
        "prompt_tokens_mean": round(float(res["prompt_tokens"].mean()), 1),
        "output_tokens_mean": round(float(res["output_tokens"].mean()), 1),
        "prompt_eval_ms_mean": round(float(res["prompt_eval_ms"].mean()), 1),
        "eval_ms_mean": round(float(res["eval_ms"].mean()), 1),
        **mem, **energy,
    }
    with open(RESULTS_DIR / f"{tag}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3.5:2b", "qwen3.5:4b"])
    ap.add_argument("--limit", type=int, default=None, help="use only the first N test sentences")
    ap.add_argument("--num-ctx", type=int, default=1024)
    ap.add_argument("--price-eur-kwh", type=float, default=0.30,
                    help="assumed electricity price, used only for the cost estimate")
    args = ap.parse_args()

    sys.stdout = Tee(RESULTS_DIR / "qwen_run_log.txt")
    print(f"\n##### Run started {datetime.now().isoformat(timespec='seconds')} #####")

    version = ollama_version()
    if version is None:
        print("[X] Ollama is not reachable on http://localhost:11434. Start Ollama and retry.")
        sys.exit(1)
    print(f"Ollama {version} | Python {platform.python_version()} | {platform.platform()}")

    client = ollama.Client()
    installed = {m.model for m in client.list().models}
    test = pd.read_csv(DATA_DIR / "test.csv")
    if args.limit:
        test = test.head(args.limit)
    warmup = pd.read_csv(DATA_DIR / "train.csv")["sentence"].head(3).tolist()
    print(f"Test sentences: {len(test)} | num_ctx: {args.num_ctx}")

    all_metrics = []
    for model in args.models:
        if not any(name == model or name.startswith(model + ":") for name in installed):
            print(f"[!] {model} is not installed (ollama pull {model}): skipped.")
            continue
        all_metrics.append(run_model(client, model, test, warmup, args))
    unload_all(client)

    # Comparison table: baseline + Qwen models
    rows = []
    base_path = RESULTS_DIR / "baseline_metrics.json"
    if base_path.exists() and not args.limit:
        b = json.loads(base_path.read_text(encoding="utf-8"))
        rows.append({"model": "TF-IDF + LogReg", "f1_macro": b["test_f1_macro"],
                     "accuracy": b["test_accuracy"],
                     **{f"f1_{c}": v for c, v in b["test_f1_per_class"].items()},
                     "latency_ms_median": b["latency_single_ms_median"],
                     "latency_ms_p95": b["latency_single_ms_p95"],
                     "invalid": 0, "vram_gb": 0})
    for m in all_metrics:
        rows.append({"model": m["model"] + " (zero-shot)", "f1_macro": m["test_f1_macro"],
                     "accuracy": m["test_accuracy"],
                     **{f"f1_{c}": v for c, v in m["test_f1_per_class"].items()},
                     "latency_ms_median": m["latency_ms_median"],
                     "latency_ms_p95": m["latency_ms_p95"],
                     "invalid": m["n_invalid"], "vram_gb": m.get("ollama_size_vram_gb"),
                     "wh_per_1000": round(m["gpu_energy_kwh_per_1000_sentences"] * 1000, 2)
                     if "gpu_energy_kwh_per_1000_sentences" in m else None})
    comp = pd.DataFrame(rows)
    name = "comparison.csv" if not args.limit else f"comparison_limit{args.limit}.csv"
    comp.to_csv(RESULTS_DIR / name, index=False)
    print(f"\n=== Comparison ===\n{comp.to_string(index=False)}")
    print(f"\nSaved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
