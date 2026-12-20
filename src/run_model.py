"""Score the validation and test sets with the existing BERT checkpoint."""
import time
import numpy as np
import pandas as pd

import config as C
import evaluate as E
import provenance as P

_cache = {}


def phishing_index(id2label):
    """Use the checkpoint labels instead of guessing from a substring."""
    labels = {int(k): str(v).strip().lower().replace("-", "_").replace(" ", "_")
              for k, v in id2label.items()}
    if set(labels) != {0, 1}:
        raise ValueError(f"Expected two output classes: {labels}")
    positive = {"phishing", "phish"}
    negative = {"benign", "legitimate", "non_phishing", "not_phishing", "safe"}
    pos = [i for i, v in labels.items() if v in positive]
    neg = [i for i, v in labels.items() if v in negative]
    if len(pos) == len(neg) == 1 and pos[0] != neg[0]:
        return pos[0]
    # The dataset card defines 0 as benign and 1 as phishing. If the
    # checkpoint only has generic labels, use that documented convention.
    if labels in ({0: "label_0", 1: "label_1"}, {0: "0", 1: "1"}):
        return 1
    raise ValueError(f"Unrecognized class mapping: {labels}. Check the model card.")


def load(revision=None):
    if "model" not in _cache:
        import torch
        from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification

        torch.set_num_threads(2)
        requested = revision or C.MODEL_REVISION
        cfg = AutoConfig.from_pretrained(C.MODEL_ID, revision=requested)
        resolved = getattr(cfg, "_commit_hash", None) or requested
        if not resolved:
            raise RuntimeError("Could not identify the model revision. Set MODEL_REVISION to a commit hash.")
        if revision and resolved != revision:
            raise RuntimeError("Model revision does not match the calibration run.")
        if cfg.num_labels != 2:
            raise ValueError("Expected a binary classification checkpoint.")
        phish_idx = phishing_index(cfg.id2label)
        tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=resolved)
        model = AutoModelForSequenceClassification.from_pretrained(
            C.MODEL_ID, revision=resolved, config=cfg)
        model.eval()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(dev)
        id2label = {int(k): str(v) for k, v in cfg.id2label.items()}
        _cache.update(tok=tok, model=model, dev=dev, phish_idx=phish_idx,
                      id2label=id2label, revision=resolved)
        print(f"Loaded {C.MODEL_ID} on {dev}; revision {resolved}; labels {id2label}; phishing index {phish_idx}")
    if revision and _cache["revision"] != revision:
        raise RuntimeError("Loaded model revision does not match requested revision.")
    return _cache


def score(texts, batch_size=C.BATCH_SIZE, show_every=20, return_prob=False, revision=None):
    """Return phishing logit minus benign logit, avoiding rounded probabilities."""
    import torch

    s = load(revision)
    texts = [str(t) for t in texts]
    margin = np.zeros(len(texts), dtype=float)
    prob = np.zeros(len(texts), dtype=float)
    other = 1 - s["phish_idx"]
    t0 = time.time()
    with torch.inference_mode():
        for bi, start in enumerate(range(0, len(texts), batch_size)):
            chunk = texts[start:start + batch_size]
            enc = s["tok"](chunk, truncation=True, max_length=C.MAX_LEN,
                           padding=True, return_tensors="pt").to(s["dev"])
            logits = s["model"](**enc).logits.float()
            m = logits[:, s["phish_idx"]] - logits[:, other]
            margin[start:start + len(chunk)] = m.cpu().numpy()
            prob[start:start + len(chunk)] = torch.sigmoid(m).cpu().numpy()
            if show_every and bi % show_every == 0:
                done = start + len(chunk)
                rate = done / max(time.time() - t0, 1e-9)
                print(f"  {done}/{len(texts)}  {rate:.2f} messages/s", flush=True)
    if not np.isfinite(margin).all():
        raise ValueError("Non-finite model scores.")
    return (margin, prob) if return_prob else margin


def calibrated_rows(y_val, val_scores, y_test, test_scores, target=C.TARGET_RECALL):
    # Only the validation labels select the threshold.
    threshold = E.threshold_for_recall(y_val, val_scores, target)
    val_row = E.summarise("bert (val)", y_val, val_scores, thr=threshold)
    test_row = E.summarise("bert (test)", y_test, test_scores, thr=threshold)
    return val_row, test_row


def main():
    split_hashes = P.split_hashes()
    val = pd.read_csv(C.DATA / "val.csv")
    test = pd.read_csv(C.DATA / "test.csv")
    for name, frame in (("val", val), ("test", test)):
        if set(frame["label"]) != {0, 1}:
            raise ValueError(f"{name} needs both classes.")

    state = load()
    print(f"Scoring {len(val)} validation messages")
    val_scores, val_probs = score(val["text"], return_prob=True)
    print(f"Scoring {len(test)} test messages")
    test_scores, test_probs = score(test["text"], return_prob=True)
    P.check_splits(split_hashes)

    for name, scores, probs in (("val", val_scores, val_probs),
                                ("test", test_scores, test_probs)):
        np.save(C.RESULTS / f"scores_bert_{name}.npy", scores)
        np.save(C.RESULTS / f"probs_bert_{name}.npy", probs)

    val_row, test_row = calibrated_rows(val["label"], val_scores, test["label"], test_scores)
    for name, row in (("val", val_row), ("test", test_row)):
        P.write_json(C.RESULTS / f"bert_{name}.json",
                     {**row, "threshold_selected_on": "val", "target_recall": C.TARGET_RECALL})
    P.write_json(C.RESULTS / "bert_run.json", {
        "model": C.MODEL_ID, "revision": state["revision"], "id2label": state["id2label"],
        "phishing_index": state["phish_idx"], "device": state["dev"],
        "score_type": "logit_margin", "max_tokens": C.MAX_LEN,
        "target_recall": C.TARGET_RECALL, "threshold_selected_on": "val",
        "threshold": val_row["threshold"], "split_hashes": split_hashes,
        "score_hashes": {name: P.sha256(C.RESULTS / name) for name in (
            "scores_bert_val.npy", "scores_bert_test.npy", "probs_bert_val.npy",
            "probs_bert_test.npy")},
        "versions": P.versions()
    })


if __name__ == "__main__":
    main()
