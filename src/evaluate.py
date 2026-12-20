"""Metrics for the claim.

The claim is about the false positive rate at a fixed recall, not about
accuracy, so the central function picks the threshold that reaches the target
recall and reports what that costs in false alarms.
"""
import numpy as np


def rates(y_true, y_pred):
    """Return (recall, fpr, precision, accuracy) for hard predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    acc = (tp + tn) / len(y_true)
    return recall, fpr, precision, acc


def threshold_for_recall(y_true, scores, target=0.95):
    """Highest threshold whose recall is still at least `target`.

    Taking the highest such threshold is the fair choice: it reaches the
    required recall while raising as few false alarms as it can.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    pos = np.sort(scores[y_true == 1])[::-1]
    if len(pos) == 0:
        return float(scores.max()) + 1.0
    # To catch at least `target` of the positives, the threshold can be no
    # higher than the score of the k-th best positive.
    k = int(np.ceil(target * len(pos)))
    k = min(max(k, 1), len(pos))
    return float(pos[k - 1])


def fpr_at_recall(y_true, scores, target=0.95):
    """The headline number: FPR when the threshold is set to hit `target` recall."""
    thr = threshold_for_recall(y_true, scores, target)
    pred = (np.asarray(scores, dtype=float) >= thr).astype(int)
    recall, fpr, precision, acc = rates(y_true, pred)
    return {"threshold": thr, "recall": recall, "fpr": fpr,
            "precision": precision, "accuracy": acc}


def summarise(name, y_true, scores, target=0.95, thr=None):
    """One row of the comparison table, printed and returned."""
    if thr is None:
        thr = threshold_for_recall(y_true, scores, target)
    pred = (np.asarray(scores, dtype=float) >= thr).astype(int)
    recall, fpr, precision, acc = rates(y_true, pred)
    row = {"system": name, "threshold": float(thr), "recall": recall,
           "fpr": fpr, "precision": precision, "accuracy": acc}
    print(f"{name:28s} thr={thr:9.4f}  recall={recall:.4f}  "
          f"FPR={fpr:.4f}  prec={precision:.4f}  acc={acc:.4f}")
    return row
