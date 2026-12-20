"""The two reference systems the model has to beat.

1. A keyword rule classifier. This stands in for the incumbent in the bank
   surveillance system that motivated the project. The keyword list is derived
   from the training split rather than written by hand, so the rules get a fair
   chance instead of being a straw man.

2. TF-IDF with logistic regression, reported as a stronger second reference.
"""
import json
import math
import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import config as C
import evaluate as E
import provenance as P

TOKEN = re.compile(r"[a-z][a-z'@$0-9]{2,}")


def tokens(text):
    return TOKEN.findall(str(text).lower())


def learn_keywords(train, k, min_count=20):
    """Pick the k tokens most associated with phishing in the training split.

    Scored by the log ratio of smoothed document frequencies in phishing
    versus benign messages. Only tokens seen often enough are considered, so
    the list is not built out of rare noise.
    """
    phish = Counter()
    benign = Counter()
    for text, label in zip(train["text"], train["label"]):
        seen = set(tokens(text))          # document frequency, not term count
        (phish if label == 1 else benign).update(seen)

    n_p = int((train["label"] == 1).sum())
    n_b = int((train["label"] == 0).sum())
    scored = []
    for tok, cp in phish.items():
        cb = benign.get(tok, 0)
        if cp + cb < min_count:
            continue
        # log ratio of smoothed document frequencies with add-one smoothing on both sides
        lo = np.log((cp + 1) / (n_p + 2)) - np.log((cb + 1) / (n_b + 2))
        scored.append((lo, tok, cp, cb))
    scored.sort(reverse=True)
    # Keep only tokens that point towards phishing. Letting negative weights in
    # would turn the rule into a bag-of-words linear model, which is a different
    # system and is already covered by the TF-IDF reference.
    scored = [s for s in scored if s[0] > 0]
    return [{"token": t, "weight": float(w), "n_phish": p, "n_benign": b}
            for w, t, p, b in scored[:k]]


def tune_keyword_size(train, val, grid=C.KEYWORD_SIZES,
                      min_count=20, target=C.TARGET_RECALL):
    """Choose the keyword list size on validation, not on test.

    A rule with too few terms may only reach the target by flagging everything; one with
    too many flags everything. Picking the size that minimises the false
    positive rate at the target recall is what giving the baseline a fair
    chance means here.
    """
    pool = learn_keywords(train, k=10 ** 6, min_count=min_count)
    best = None
    print(f"tuning keyword list size ({len(pool)} positive-weight tokens available)")
    for k in grid:
        if k > len(pool):
            continue
        kws = pool[:k]
        s = keyword_scores(val["text"], kws)
        r = E.fpr_at_recall(val["label"], s, target)
        cover = float((s[val["label"] == 1] > 0).mean())
        usable = r["recall"] >= target - 0.001 and r["threshold"] > 0
        print(f"  k={k:5d}  phishing covered {cover:.3f}  "
              f"FPR {r['fpr']:.4f}{'' if usable else '   (cannot reach target)'}")
        if usable and (best is None or r["fpr"] < best[1]):
            best = (k, r["fpr"])
    if best is None:
        raise SystemExit("no keyword list size reaches the target recall")
    print(f"  chosen k={best[0]} (validation FPR {best[1]:.4f})")
    return pool[:best[0]], best[0]


def keyword_scores(texts, keywords):
    """Score a message by the total weight of the distinct keywords it contains."""
    weight = {k["token"]: k["weight"] for k in keywords}
    out = []
    for text in texts:
        seen = set(tokens(text))
        out.append(float(math.fsum(weight[t] for t in seen if t in weight)))
    return np.array(out)


def main():
    split_hashes = P.split_hashes()
    train = pd.read_csv(C.DATA / "train.csv")
    val = pd.read_csv(C.DATA / "val.csv")
    test = pd.read_csv(C.DATA / "test.csv")

    for frame in (train, val, test):
        if set(frame["label"]) != {0, 1}:
            raise ValueError("Each split must contain both classes.")

    # ---- 1. keyword rules -------------------------------------------------
    keywords, chosen_k = tune_keyword_size(train, val)
    (C.RESULTS / "keywords.json").write_text(json.dumps(keywords, indent=2))
    print(f"\nkeyword list: {len(keywords)} terms; top 15:",
          ", ".join(k["token"] for k in keywords[:15]))

    kw_val = keyword_scores(val["text"], keywords)
    kw_test = keyword_scores(test["text"], keywords)
    # Threshold tuned on validation, then applied unchanged to test.
    thr_kw = E.threshold_for_recall(val["label"], kw_val, C.TARGET_RECALL)

    rows = []
    rows.append(E.summarise("keyword rules (val)", val["label"], kw_val,
                            thr=thr_kw))
    rows.append(E.summarise("keyword rules (test)", test["label"], kw_test,
                            thr=thr_kw))

    # ---- 2. TF-IDF + logistic regression ----------------------------------
    vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=3,
                          ngram_range=(1, 2), max_features=200_000,
                          strip_accents="unicode")
    Xtr = vec.fit_transform(train["text"])
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(Xtr, train["label"])

    lr_val = clf.predict_proba(vec.transform(val["text"]))[:, 1]
    lr_test = clf.predict_proba(vec.transform(test["text"]))[:, 1]
    thr_lr = E.threshold_for_recall(val["label"], lr_val, C.TARGET_RECALL)
    rows.append(E.summarise("tfidf+logreg (val)", val["label"], lr_val,
                            thr=thr_lr))
    rows.append(E.summarise("tfidf+logreg (test)", test["label"], lr_test,
                            thr=thr_lr))

    P.check_splits(split_hashes)
    np.save(C.RESULTS / "scores_keyword_val.npy", kw_val)
    np.save(C.RESULTS / "scores_tfidf_val.npy", lr_val)
    np.save(C.RESULTS / "scores_keyword_test.npy", kw_test)
    np.save(C.RESULTS / "scores_tfidf_test.npy", lr_test)
    P.write_json(C.RESULTS / "baseline_thresholds.json",
                 {"threshold_keyword": float(thr_kw),
               "threshold_tfidf": float(thr_lr),
               "keyword_list_size": int(chosen_k),
               "target_recall": C.TARGET_RECALL,
               "selected_on": "val",
               "split_hashes": split_hashes,
               "keywords_sha256": P.sha256(C.RESULTS / "keywords.json"),
               "score_hashes": {name: P.sha256(C.RESULTS / name) for name in
                                ("scores_keyword_val.npy", "scores_tfidf_val.npy",
                                 "scores_keyword_test.npy", "scores_tfidf_test.npy")},
               "versions": P.versions()})
    pd.DataFrame(rows).to_csv(C.RESULTS / "baselines.csv", index=False)
    print("\nwrote results/baselines.csv")


if __name__ == "__main__":
    main()
