"""The perturbation study: a robustness probe.

The question is what happens when the wording of a phishing message changes
while attempting to retain the original label. Meaning preservation is not
guaranteed. Only phishing messages are perturbed, so the study measures recall,
not changes in false positive rate. Both thresholds are selected on clean
validation data and held fixed.

Three perturbation families, each with a strength between 0 and 1 giving the
fraction of eligible targets that are altered:

  synonym   word substitutions
  obfuscate character changes
  dropkw    remove words from the learned keyword list

Run one configuration:
    python src/perturb.py --kind obfuscate --strength 0.5
"""
import argparse
import json
import random
import re
import numpy as np
import pandas as pd

import config as C
import provenance as P

# Original substitution dictionary; semantic equivalence is not guaranteed.
SYNONYMS = {
    "verify": "confirm", "verification": "confirmation", "account": "profile",
    "urgent": "immediate", "urgently": "immediately", "click": "select",
    "password": "passcode", "login": "sign-in", "update": "refresh",
    "suspended": "paused", "security": "safety", "alert": "notice",
    "confirm": "validate", "immediately": "right away", "expire": "lapse",
    "expired": "lapsed", "bank": "financial institution", "credentials": "login details",
    "invoice": "bill", "payment": "transfer", "unauthorized": "unapproved",
    "detected": "noticed", "required": "needed", "access": "entry",
    "limited": "restricted", "restore": "reinstate", "billing": "invoicing",
    "notification": "message", "customer": "client", "service": "support",
    "please": "kindly", "warning": "caution", "failure": "problem",
    "information": "details",
    "message": "note",
    "email": "mail",
    "send": "forward",
    "receive": "get",
    "reply": "respond",
    "request": "ask for",
    "provide": "supply",
    "contact": "reach",
    "support": "help",
    "team": "group",
    "company": "firm",
    "business": "trade",
    "offer": "deal",
    "free": "no-cost",
    "money": "funds",
    "cash": "money",
    "credit": "charge",
    "card": "payment card",
    "transfer": "transaction",
    "order": "purchase",
    "delivery": "shipment",
    "address": "location",
    "number": "figure",
    "date": "day",
    "time": "moment",
    "today": "this day",
    "now": "at present",
    "soon": "shortly",
    "check": "review",
    "review": "examine",
    "change": "modify",
    "cancel": "call off",
    "complete": "finish",
    "start": "begin",
    "end": "finish",
    "open": "launch",
    "close": "shut",
    "read": "go through",
    "write": "compose",
    "call": "phone",
    "visit": "go to",
    "report": "statement",
    "problem": "issue",
    "error": "fault",
    "issue": "matter",
    "system": "platform",
    "server": "host",
    "website": "site",
    "link": "address",
    "page": "screen",
    "file": "document",
    "document": "file",
    "attach": "include",
    "download": "retrieve",
    "install": "set up",
    "program": "application",
    "software": "program",
    "user": "member",
    "name": "title",
    "sign": "log",
    "enter": "input",
    "submit": "send in",
    "form": "sheet",
    "list": "set",
    "price": "cost",
    "cost": "price",
    "pay": "settle",
    "charge": "fee",
    "fee": "charge",
    "amount": "sum",
    "total": "sum",
    "new": "fresh",
    "old": "previous",
    "last": "final",
    "first": "initial",
    "next": "following",
    "important": "significant",
    "special": "particular",
    "great": "excellent",
    "good": "fine",
    "best": "finest",
    "help": "assist",
    "need": "require",
    "want": "wish",
    "make": "create",
    "take": "accept",
    "give": "hand",
    "work": "function",
    "use": "employ",
    "find": "locate",
    "know": "understand",
    "think": "believe",
    "see": "view",
    "look": "glance",
    "come": "arrive",
    "go": "travel",
    "get": "obtain",
    "keep": "retain",
}

LEET = str.maketrans({"a": "@", "o": "0", "i": "1", "e": "3", "s": "$"})


def _word_spans(text):
    return list(re.finditer(r"[A-Za-z][A-Za-z'-]*", text))


def synonym(text, strength, rng):
    """Replace a fraction of the words that have a listed synonym."""
    spans = [m for m in _word_spans(text) if m.group(0).lower() in SYNONYMS]
    if not spans:
        return text, 0
    pick = _choose(spans, strength, rng)
    return _splice(text, [(m, SYNONYMS[m.group(0).lower()]) for m in pick]), len(pick)


def obfuscate(text, strength, rng, targets):
    """Leetspeak a fraction of the occurrences of the trigger terms."""
    tl = set(targets)
    spans = [m for m in _word_spans(text) if m.group(0).lower() in tl]
    if not spans:
        return text, 0
    pick = _choose(spans, strength, rng)
    return _splice(text, [(m, m.group(0).translate(LEET)) for m in pick]), len(pick)


def dropkw(text, strength, rng, targets):
    """Delete a fraction of the occurrences of the baseline's top keywords."""
    tl = set(targets)
    spans = [m for m in _word_spans(text) if m.group(0).lower() in tl]
    if not spans:
        return text, 0
    pick = _choose(spans, strength, rng)
    return _splice(text, [(m, "") for m in pick]), len(pick)


def _choose(spans, strength, rng):
    """Take ceil(strength * n) of the spans, chosen without replacement."""
    n = int(np.ceil(strength * len(spans)))
    n = min(max(n, 0), len(spans))
    idx = sorted(rng.sample(range(len(spans)), n))
    return [spans[i] for i in idx]


def _splice(text, edits):
    """Apply (match, replacement) edits back to front so offsets stay valid."""
    out = text
    for m, rep in sorted(edits, key=lambda e: e[0].start(), reverse=True):
        out = out[:m.start()] + rep + out[m.end():]
    return re.sub(r"\s{2,}", " ", out).strip()


def apply_perturbation(texts, kind, strength, targets, seed=0):
    """Return perturbed texts and the mean number of edits per message."""
    rng = random.Random(seed)
    out, counts = [], []
    for t in texts:
        t = str(t)
        if kind == "synonym":
            new, n = synonym(t, strength, rng)
        elif kind == "obfuscate":
            new, n = obfuscate(t, strength, rng, targets)
        elif kind == "dropkw":
            new, n = dropkw(t, strength, rng, targets)
        elif kind == "none":
            new, n = t, 0
        else:
            raise ValueError(f"unknown perturbation {kind}")
        out.append(new)
        counts.append(n)
    return out, float(np.mean(counts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True,
                    choices=["none", "synonym", "obfuscate", "dropkw"])
    ap.add_argument("--strength", type=float, required=True)
    ap.add_argument("--seed", type=int, default=C.PERT_SEED)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    import run_model
    import baselines as B
    import evaluate as E
    from compare import load_runs, load_scores

    test = pd.read_csv(C.DATA / "test.csv")
    keywords = P.read_json(C.RESULTS / "keywords.json")
    thr, bert_run = load_runs()
    val = pd.read_csv(C.DATA / "val.csv")
    threshold_bert = E.threshold_for_recall(val["label"],
        load_scores("scores_bert_val.npy", len(val)), C.TARGET_RECALL)
    if threshold_bert != bert_run["threshold"]:
        raise ValueError("BERT calibration threshold does not match validation scores.")
    if not 0 <= a.strength <= 1 or (a.kind == "none" and a.strength != 0):
        raise ValueError("Invalid perturbation strength.")
    # These two original tests use the entire learned keyword list.
    targets = [k["token"] for k in keywords]

    # Only the phishing messages are perturbed, and the same fixed subsample is
    # used for every configuration so the curves are comparable.
    phish = test[test["label"] == 1].reset_index(drop=True)
    if C.PERT_SAMPLE and len(phish) > C.PERT_SAMPLE:
        phish = phish.sample(n=C.PERT_SAMPLE,
                             random_state=C.SPLIT_SEED).reset_index(drop=True)
    pert, mean_edits = apply_perturbation(phish["text"], a.kind, a.strength,
                                          targets, a.seed)
    print(f"{a.kind} @ {a.strength}: {len(pert)} phishing messages, "
          f"{mean_edits:.2f} edits per message on average")

    row = {"kind": a.kind, "strength": a.strength, "seed": a.seed,
           "n": len(pert), "mean_edits": mean_edits,
           "changed_messages": sum(a != b for a, b in zip(phish["text"], pert)),
           "threshold_selected_on": "val", "threshold_keyword": thr["threshold_keyword"],
           "threshold_bert": threshold_bert, "keyword_list_size": len(keywords),
           "model_revision": bert_run["revision"],
           "test_sha256": bert_run["split_hashes"]["test"],
           "bert_run_sha256": P.sha256(C.RESULTS / "bert_run.json"),
           "baseline_run_sha256": P.sha256(C.RESULTS / "baseline_thresholds.json"),
           "sample_seed": C.SPLIT_SEED, "sample_cap": C.PERT_SAMPLE}

    # Each system keeps the threshold it was given on clean validation data.
    kw = B.keyword_scores(pert, keywords)
    row["recall_keyword"] = float((kw >= thr["threshold_keyword"]).mean())

    # Reuse clean test scores for the no-change control; no extra inference.
    if a.kind == "none":
        clean_test = test[test["label"] == 1].reset_index(drop=True)
        clean_scores = load_scores("scores_bert_test.npy", len(test))[test["label"].to_numpy() == 1]
        if C.PERT_SAMPLE and len(clean_test) > C.PERT_SAMPLE:
            indices = clean_test.sample(n=C.PERT_SAMPLE, random_state=C.SPLIT_SEED).index.to_numpy()
            clean_scores = clean_scores[indices]
        bert = clean_scores
    else:
        bert = run_model.score(pert, revision=bert_run["revision"])
    row["recall_bert"] = float((bert >= threshold_bert).mean())

    tag = a.tag or f"{a.kind}_{a.strength:g}"
    np.save(C.RESULTS / f"pert_scores_bert_{tag}.npy", bert)
    P.write_json(C.RESULTS / f"pert_{tag}.json", row)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
