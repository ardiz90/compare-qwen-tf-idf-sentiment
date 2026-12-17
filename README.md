# Qwen (local LLM) vs TF-IDF for financial news sentiment

Can a small LLM running locally, with **no training** (zero-shot), classify the sentiment of financial news
better than a classic TF-IDF + logistic regression model trained on labelled data? And at what cost in latency,
memory and energy?

> Work in progress. Results and analysis will be added here.

## Data
[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014),
`Sentences_AllAgree` subset (sentences on which all annotators agreed): 2,264 sentences, 2,259 after removing
duplicates. Stratified 80/20 split (seed 42): 1,807 train, 452 test. Licence CC BY-NC-SA 3.0: the data is not
included in this repo, `src/01_prepare_data.py` downloads it.

## Models
| Model | How it learns |
|---|---|
| TF-IDF (1-2 grams) + logistic regression | Trained on the 1,807 train sentences; hyper-parameters chosen with 5-fold CV |
| `qwen3.5:2b`, `qwen3.5:4b` via Ollama | Zero-shot: an instruction only, output forced to JSON with one of the 3 labels |

## Metrics
Macro F1 (the classes are imbalanced: 61 % neutral), confusion matrix, latency per sentence, GPU memory, energy.

## Hardware
Windows laptop, Ryzen 7 5800H, 16 GB RAM, RTX 3060 Laptop (6 GB VRAM).

## Setup
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3.5:2b
ollama pull qwen3.5:4b
```

## Run
Double-click `run_all.bat`, or run the scripts in `src/` in order with `.\.venv\Scripts\python.exe`.
