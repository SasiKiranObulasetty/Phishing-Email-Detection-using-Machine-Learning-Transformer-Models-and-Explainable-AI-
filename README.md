# Phishing Email Detection using NLP & Transformers

Comparative study and implementation of phishing email classification on the SpamAssassin corpus, evaluating a classical TF-IDF + Multinomial Naive Bayes baseline alongside fine-tuned `bert-base-uncased` and `roberta-base` transformers with local model explainability via LIME.

## Overview

This repository contains the complete training/evaluation notebook (`ML_Project (1).ipynb`), academic project report (`ML-Project-6th_sem.pdf`), and dataset (`SpamAssasin.csv`) comparing:

1. **Classical Baseline:** TF-IDF vectorization (`4,633 x 87,950` feature matrix) + Multinomial Naive Bayes (`MultinomialNB`)
2. **Transformer Models:** Fine-tuned `bert-base-uncased` (`BertForSequenceClassification`) and `roberta-base` (`RobertaForSequenceClassification`) via Hugging Face `Trainer`
3. **Explainability:** Token-level prediction explanations generated with `LimeTextExplainer` (`lime`)

## Dataset

- **File:** `SpamAssasin.csv` (bundled in this repository; ~14.2 MB)
- **Train / Test Split:** `4,633` training samples / `1,159` test samples (`821` class `0`, `338` class `1`)

## Verified Evaluation Results (Saved Notebook Outputs)

| Model | Test Accuracy | Notes |
| --- | --- | --- |
| TF-IDF + Multinomial Naive Bayes | **91.80%** (`0.918033`) | TF-IDF vocabulary size `87,950` |
| BERT (`bert-base-uncased`) | **98.71%** (`0.987058`) | Sequence classification via `Trainer` |
| RoBERTa (`roberta-base`) | **99.14%** (`0.991372`) | Highest classification accuracy; explained with LIME |

## Technology Stack

- **Data & Classical ML:** `pandas`, `numpy`, `scikit-learn`
- **Deep Learning & Transformers:** `torch`, `transformers`
- **Visualization & Explainability:** `matplotlib`, `seaborn`, `lime`

## Setup & Execution

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook "ML_Project (1).ipynb"
```

> **Hardware Note:** Fine-tuning `bert-base-uncased` and `roberta-base` is compute-intensive and downloads pretrained weights from Hugging Face Hub on first run. A CUDA-capable GPU is recommended if re-running training cells end-to-end.

## Repository Contents

- `ML_Project (1).ipynb` — End-to-end preprocessing, TF-IDF + NB baseline, BERT & RoBERTa fine-tuning, confusion matrices, and LIME explanations
- `ML-Project-6th_sem.pdf` — Academic project report
- `SpamAssasin.csv` — Email dataset used in the notebook
- `requirements.txt` — Python dependencies derived directly from notebook imports
- `.gitignore` — Excludes Python caches, checkpoints, virtual environments, and `.env` files
