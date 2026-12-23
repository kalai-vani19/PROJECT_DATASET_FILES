# Abusive comment detection: experiment files

Code, predictions and results for the manuscript
"AI-Based Real-Time Abusive Comment Prevention and Accountability System for Social Media".

This repository does **not** contain the Civil Comments comment text. Download the dataset yourself (see below).

## Files

| File | Contents |
|---|---|
| `run_baselines.py` | Trains and evaluates the four classical models (and optionally DistilBERT) on a stratified 70/10/20 split. |
| `intervention_eval.py` | Applies the post / nudge / block rule to saved predictions and reports the intervention results. |
| `results_table.csv` | Toxic-class precision, recall, F1 with bootstrap 95% CIs, ROC-AUC, PR-AUC, confusion counts and latency. |
| `run_meta.json` | Seed, sample size and split sizes used for the results. |
| `predictions.pkl` | Validation and test probabilities and labels for each model. Contains no comment text. |
| `intervention_results.json` | Counts and rates for the intervention rule on the test set. |

## Dataset

Civil Comments (Jigsaw Unintended Bias in Toxicity Classification).
- Kaggle: search for "Jigsaw Unintended Bias in Toxicity Classification" (file `train.csv`)
- Or Hugging Face: `google/civil_comments`

The scripts need a CSV with two columns: `comment_text` and `toxicity` (a score in [0, 1]).
A comment is labelled toxic when `toxicity >= 0.5`.

## Reproducing the results

Install the requirements:

```bash
pip install numpy pandas scikit-learn
```

Classical models (CPU, about 10 to 15 minutes):

```bash
python run_baselines.py --data civil_comments.csv --n 50000 --out .
```

DistilBERT (GPU recommended, about 20 to 40 minutes on a T4):

```bash
pip install transformers torch
python run_baselines.py --data civil_comments.csv --n 50000 --out . --transformers distilbert-base-uncased
```

Intervention test (uses the saved predictions):

```bash
python intervention_eval.py --preds predictions.pkl --model DistilBERT --out .
```

## Notes

- The sample is drawn with a streaming shuffle (buffer 10,000, seed 42), so it is approximately, not exactly, a uniform random sample of the full dataset.
- Results use seed 42 and a single training run. Latency values depend on hardware: classical models were timed on a Google Colab CPU, DistilBERT on a Tesla T4 GPU.
- The class weight of 11.4 for the toxic class was set by hand. The raw probabilities are overestimated, and the paper reports Platt-calibrated scores (slope 0.52, intercept −1.48, fitted on the validation set).

## Licence

Code: [choose a licence, for example MIT].
The Civil Comments data is distributed under its own terms; check them before redistributing any part of it.
