"""Compare the test curves separately from the frozen validation thresholds."""
import numpy as np
import pandas as pd

import config as C
import evaluate as E
import provenance as P


def load_runs():
    baseline = P.read_json(C.RESULTS / "baseline_thresholds.json")
    bert = P.read_json(C.RESULTS / "bert_run.json")
    for meta in (baseline, bert):
        P.check_splits(meta["split_hashes"])
        if meta["target_recall"] != C.TARGET_RECALL:
            raise ValueError("Target recall has changed. Re-run scoring.")
        if any(P.sha256(C.RESULTS / name) != digest
               for name, digest in meta["score_hashes"].items()):
            raise ValueError("Score files changed. Re-run scoring.")
    if baseline["keywords_sha256"] != P.sha256(C.RESULTS / "keywords.json"):
        raise ValueError("Keyword file changed. Re-run baselines.")
    if baseline["selected_on"] != "val" or bert["threshold_selected_on"] != "val":
        raise ValueError("Both thresholds must be selected on validation.")
    if bert["model"] != C.MODEL_ID or bert["max_tokens"] != C.MAX_LEN:
        raise ValueError("BERT settings changed. Re-run inference.")
    val = pd.read_csv(C.DATA / "val.csv")
    for name, key in (("keyword", "threshold_keyword"), ("tfidf", "threshold_tfidf")):
        scores = load_scores(f"scores_{name}_val.npy", len(val))
        if E.threshold_for_recall(val["label"], scores, C.TARGET_RECALL) != baseline[key]:
            raise ValueError(f"{name} threshold does not match validation scores.")
    return baseline, bert


def load_scores(name, n):
    scores = np.load(C.RESULTS / name, allow_pickle=False)
    if scores.shape != (n,) or not np.isfinite(scores).all():
        raise ValueError(f"Wrong shape or invalid values: {name}")
    return scores


def main():
    baseline, bert_run = load_runs()
    test = pd.read_csv(C.DATA / "test.csv")
    val = pd.read_csv(C.DATA / "val.csv")
    y = test["label"].to_numpy()
    scores = {
        "keyword rules": load_scores("scores_keyword_test.npy", len(y)),
        "tfidf + logreg": load_scores("scores_tfidf_test.npy", len(y)),
        "bert-finetuned-phishing": load_scores("scores_bert_test.npy", len(y))
    }
    bert_val = load_scores("scores_bert_val.npy", len(val))
    thr = E.threshold_for_recall(val["label"], bert_val, C.TARGET_RECALL)
    if thr != bert_run["threshold"]:
        raise ValueError("BERT threshold is not the recorded validation threshold.")
    thresholds = {
        "keyword rules": baseline["threshold_keyword"],
        "tfidf + logreg": baseline["threshold_tfidf"],
        "bert-finetuned-phishing": thr
    }

    # The model card reports an evaluation on a different test population.
    # A margin of zero corresponds to the usual binary probability cut of 0.5.
    recall, fpr, precision, acc = E.rates(y, scores["bert-finetuned-phishing"] >= 0)
    observed = {"accuracy": acc, "precision": precision, "recall": recall,
                "false_positive_rate": fpr}
    P.write_json(C.RESULTS / "replication_anchor.json", {
        "n_test": len(y), "phishing_fraction": float(y.mean()), "observed": observed,
        "card": C.CARD_METRICS,
        "gap": {k: observed[k] - v for k, v in C.CARD_METRICS.items()},
        "note": "Different evaluation population; training overlap is possible."
    })

    # Descriptive curve readings: use test labels to select an operating point.
    # This is not an evaluation of a threshold available before observing the test set.
    print("Test-curve comparison (target recall at least 0.95)")
    curve = pd.DataFrame([E.summarise(name, y, sc, C.TARGET_RECALL)
                          for name, sc in scores.items()])
    curve["threshold_selected_on"] = "test"
    curve.to_csv(C.RESULTS / "claim_table.csv", index=False)

    print("Test performance at validation-selected thresholds")
    frozen = pd.DataFrame([E.summarise(name, y, sc, thr=thresholds[name])
                           for name, sc in scores.items()])
    frozen["threshold_selected_on"] = "val"
    frozen.to_csv(C.RESULTS / "validation_threshold_test.csv", index=False)

    kw, _, bt = curve.to_dict("records")
    kw_frozen, _, bt_frozen = frozen.to_dict("records")
    P.write_json(C.RESULTS / "verdict.json", {
        "target_recall": C.TARGET_RECALL,
        "test_curve": {
            "bert_fpr": bt["fpr"], "keyword_fpr": kw["fpr"],
            "bert_recall": bt["recall"], "keyword_recall": kw["recall"],
            "bert_under_5pct": bool(bt["fpr"] < 0.05),
            "keyword_over_20pct": bool(kw["fpr"] > 0.20),
            "both_numeric_conditions_met": bool(bt["fpr"] < 0.05 and kw["fpr"] > 0.20)
        },
        "validation_threshold_test": {
            "bert_fpr": bt_frozen["fpr"], "keyword_fpr": kw_frozen["fpr"],
            "bert_recall": bt_frozen["recall"], "keyword_recall": kw_frozen["recall"],
            "recall_target_met": {
                "bert": bool(bt_frozen["recall"] >= C.TARGET_RECALL),
                "keyword": bool(kw_frozen["recall"] >= C.TARGET_RECALL)
            }
        },
        "limitation": "The checkpoint was fine-tuned using the same dataset source. "
                      "Exact training/test overlap is unknown. Numeric curve results "
                      "alone do not establish performance on independent data."
    })


if __name__ == "__main__":
    main()
