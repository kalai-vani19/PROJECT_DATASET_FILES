%%writefile intervention_eval.py
"""
End-to-end evaluation of the intervention layer (Eq. 2), run on saved predictions.

Rule, fixed BEFORE looking at the test set:
  * nudge threshold t_nudge = F1-optimal threshold on the VALIDATION set
  * block threshold t_block = lowest threshold >= t_nudge whose VALIDATION precision is >= 0.90
    (if no threshold reaches 0.90, blocking is switched off, t_block = 1.0)
  * post:   p <  t_nudge
  * nudge:  t_nudge <= p < t_block
  * block:  p >= t_block

Stopped toxic comments:
  * blocked toxic comments are counted as stopped
  * nudged toxic comments are reported separately, with assumed edit rates (sensitivity analysis)
"""
import argparse, pickle, json
import numpy as np
from sklearn.metrics import precision_recall_fscore_support


def best_f1_threshold(y, p):
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(np.round(p, 4)):
        pred = (p >= t).astype(int)
        f1 = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)[2]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def block_threshold(y, p, t_nudge, min_precision=0.90):
    for t in sorted(set(np.round(p[p >= t_nudge], 4))):
        pred = p >= t
        if pred.sum() == 0:
            continue
        if (y[pred] == 1).mean() >= min_precision:
            return float(t)
    return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="predictions.pkl")
    ap.add_argument("--model", default="DistilBERT")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    preds = pickle.load(open(args.preds, "rb"))
    name = [k for k in preds if args.model.lower() in k.lower()][0]
    p_val, p_test, y_val, y_test = preds[name]
    p_val, p_test = np.asarray(p_val), np.asarray(p_test)
    y_val, y_test = np.asarray(y_val), np.asarray(y_test)

    t_nudge = best_f1_threshold(y_val, p_val)
    t_block = block_threshold(y_val, p_val, t_nudge)

    r = np.where(p_test >= t_block, "block", np.where(p_test >= t_nudge, "nudge", "post"))
    tox, non = y_test == 1, y_test == 0
    n_tox, n_non = int(tox.sum()), int(non.sum())

    stats = {
        "model": name,
        "t_nudge": round(t_nudge, 4),
        "t_block": round(t_block, 4),
        "test_toxic": n_tox,
        "test_non_toxic": n_non,
        "toxic_blocked": int((r[tox] == "block").sum()),
        "toxic_nudged": int((r[tox] == "nudge").sum()),
        "toxic_posted": int((r[tox] == "post").sum()),
        "nontoxic_blocked": int((r[non] == "block").sum()),
        "nontoxic_nudged": int((r[non] == "nudge").sum()),
        "nontoxic_posted": int((r[non] == "post").sum()),
    }
    stats["stopped_rate_blocked_only"] = round(stats["toxic_blocked"] / n_tox, 4)
    stats["missed_rate_posted"] = round(stats["toxic_posted"] / n_tox, 4)
    stats["false_block_rate"] = round(stats["nontoxic_blocked"] / n_non, 4)
    stats["false_nudge_rate"] = round(stats["nontoxic_nudged"] / n_non, 4)
    stats["sensitivity_stopped_if_rho"] = {
        str(rho): round((stats["toxic_blocked"] + rho * stats["toxic_nudged"]) / n_tox, 4)
        for rho in (0.2, 0.4, 0.6)
    }
    print(json.dumps(stats, indent=2))
    with open(f"{args.out}/intervention_results.json", "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
