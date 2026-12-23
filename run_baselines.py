"""
Baseline comparison for the abusive-comment detection study.

Input : CSV with columns comment_text and toxicity (Civil Comments, score in [0, 1]).
Output: results_table.csv, run_meta.json and predictions.pkl (validation and test
        probabilities and labels for every model, used by intervention_eval.py).

Protocol (matches the manuscript, Sections 2.6-2.7):
  * label = toxicity >= 0.5
  * stratified random sample of N comments (seed 42)
  * stratified 70 / 10 / 20 split into train / validation / test
  * each model's decision threshold maximises toxic-class F1 on the VALIDATION set,
    then is applied once to the TEST set
  * toxic-class precision, recall and F1 with bootstrap 95% CIs, ROC-AUC, PR-AUC,
    confusion counts and per-comment latency

Usage:
  python run_baselines.py --data civil_comments.csv --n 50000 --out .
  python run_baselines.py --data civil_comments.csv --n 50000 --out . \
      --transformers distilbert-base-uncased        (needs GPU; see README)
"""
import argparse, json, pickle, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, average_precision_score, confusion_matrix)

SEED = 42
THRESHOLD = 0.5
PREDS = {}   # model name -> (p_val, p_test, y_val, y_test); saved to predictions.pkl


def load_sample(path, n, seed):
    df = pd.read_csv(path)
    df = df.dropna(subset=["comment_text", "toxicity"]).reset_index(drop=True)
    df["label"] = (df["toxicity"] >= THRESHOLD).astype(int)
    if n < len(df):
        df, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return df.reset_index(drop=True)


def split(df, seed):
    # 70 / 10 / 20 stratified split, so the training set grows with the sample
    tr, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    va, te = train_test_split(rest, test_size=2 / 3, stratify=rest["label"], random_state=seed)
    return tr, va, te


def best_threshold(y_val, p_val):
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(np.round(p_val, 4)):
        pred = (p_val >= t).astype(int)
        f1 = precision_recall_fscore_support(y_val, pred, average="binary", zero_division=0)[2]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def bootstrap_f1_ci(y, pred, reps=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(reps):
        idx = rng.integers(0, len(y), len(y))
        scores.append(precision_recall_fscore_support(y[idx], pred[idx], average="binary", zero_division=0)[2])
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def latency_ms(predict_one, texts, k=100):
    """Mean time to score one comment with single-item calls, after a warm-up."""
    sample = list(texts[:k])
    predict_one(sample[0])
    t0 = time.perf_counter()
    for s in sample:
        predict_one(s)
    return 1000 * (time.perf_counter() - t0) / len(sample)


def evaluate(name, p_val, y_val, p_test, y_test, texts_test, predict_one):
    PREDS[name] = (np.asarray(p_val), np.asarray(p_test), np.asarray(y_val), np.asarray(y_test))
    t = best_threshold(y_val, p_val)
    pred = (p_test >= t).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)
    lo, hi = bootstrap_f1_ci(y_test, pred)
    cm = confusion_matrix(y_test, pred)
    return {
        "model": name,
        "threshold": round(t, 4),
        "accuracy": accuracy_score(y_test, pred),
        "toxic_precision": p,
        "toxic_recall": r,
        "toxic_f1": f1,
        "toxic_f1_ci95_low": lo,
        "toxic_f1_ci95_high": hi,
        "roc_auc": roc_auc_score(y_test, p_test),
        "pr_auc": average_precision_score(y_test, p_test),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        "latency_ms_per_comment": latency_ms(predict_one, texts_test) if predict_one else None,
    }


def run_traditional(tr, va, te):
    results = []
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
    Xtr = vec.fit_transform(tr.comment_text)          # fit on the training split only
    Xva, Xte = vec.transform(va.comment_text), vec.transform(te.comment_text)
    ytr, yva, yte = tr.label.values, va.label.values, te.label.values
    texts = te.comment_text.tolist()

    models = {
        "Multinomial NB (TF-IDF)": MultinomialNB(alpha=0.1),
        "Logistic Regression (TF-IDF)": LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0),
        "Linear SVM (TF-IDF, calibrated)": CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=1.0), cv=3),
        "Random Forest (TF-IDF)": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                        n_jobs=-1, random_state=SEED),
    }
    for name, clf in models.items():
        clf.fit(Xtr, ytr)
        pv = clf.predict_proba(Xva)[:, 1]
        pt = clf.predict_proba(Xte)[:, 1]

        def one(s, clf=clf, vec=vec):
            return clf.predict_proba(vec.transform([s]))[:, 1]

        results.append(evaluate(name, pv, yva, pt, yte, texts, one))
    return results


def run_transformer(tr, va, te, model_name, epochs=3, max_len=128, lr=2e-5, bs=16):
    """Fine-tune a transformer classifier. Requires torch, transformers and a GPU."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(dev)

    def encode(df):
        enc = tok(df.comment_text.tolist(), truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt")
        return list(zip(enc["input_ids"], enc["attention_mask"], torch.tensor(df.label.values)))

    dl = DataLoader(encode(tr), batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 11.4]).to(dev))  # class weight used in the paper

    model.train()
    for _ in range(epochs):
        for ids, mask, y in dl:
            out = model(input_ids=ids.to(dev), attention_mask=mask.to(dev))
            loss = loss_fn(out.logits, y.to(dev))
            loss.backward(); opt.step(); sch.step(); opt.zero_grad()

    model.eval()

    @torch.no_grad()
    def probs(texts):
        out = []
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(dev)
            out.append(torch.softmax(model(**enc).logits, -1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    pv = probs(va.comment_text.tolist())
    pt = probs(te.comment_text.tolist())

    def one(s):
        return probs([s])

    return evaluate(model_name, pv, va.label.values, pt, te.label.values,
                    te.comment_text.tolist(), one)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--transformers", nargs="*", default=[])
    ap.add_argument("--out", default=".")
    args = ap.parse_args(argv)

    df = load_sample(args.data, args.n, SEED)
    tr, va, te = split(df, SEED)
    print(f"sample={len(df)} toxic={df.label.mean():.3f} | train={len(tr)} val={len(va)} "
          f"test={len(te)} test_toxic={int(te.label.sum())}")

    results = run_traditional(tr, va, te)
    for m in args.transformers:
        results.append(run_transformer(tr, va, te, m))

    table = pd.DataFrame(results)
    table.to_csv(f"{args.out}/results_table.csv", index=False)
    with open(f"{args.out}/predictions.pkl", "wb") as f:
        pickle.dump(PREDS, f)
    cols = ["model", "toxic_precision", "toxic_recall", "toxic_f1", "toxic_f1_ci95_low",
            "toxic_f1_ci95_high", "roc_auc", "pr_auc", "accuracy", "latency_ms_per_comment"]
    print(table[cols].round(4).to_string(index=False))
    with open(f"{args.out}/run_meta.json", "w") as f:
        json.dump({"seed": SEED, "threshold_label": THRESHOLD, "n": len(df),
                   "split": [len(tr), len(va), len(te)], "transformers": args.transformers}, f, indent=2)


if __name__ == "__main__":
    main()
