"""Download the phishing dataset, isolate the email-like messages, and split.

A note on "the email subset". The dataset ships four files. `texts.json` is the
one holding natural-language messages, and its README says it combines the
Kaggle mail corpus (18,000+ Enron emails) with a 5,971-message SMS corpus. The
records carry only `text` and `label`, with no field marking which source a row
came from, so the email rows cannot be selected exactly.

This script applies a minimum length of MIN_CHARS. Some short emails
will be removed and some long SMS messages may remain. It is a proxy, not
an exact selection. `--no-filter` reproduces the unfiltered numbers as a
sensitivity check.
"""
import argparse
from pathlib import Path
import json
import re
import pandas as pd
from huggingface_hub import hf_hub_download

import config as C
import provenance as P


def clean(t):
    """Light normalisation only; the model expects raw-ish text."""
    t = str(t).replace("\r", " ")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-filter", action="store_true",
                    help="keep SMS-length messages too (sensitivity check)")
    a = ap.parse_args()

    path = hf_hub_download(C.DATASET_ID, "texts.json", repo_type="dataset",
                           revision=C.DATASET_REVISION)
    with open(path, encoding="utf-8") as f:
        df = pd.DataFrame(json.load(f))
    print(f"texts.json: {len(df)} rows, columns {list(df.columns)}")

    raw_count = len(df)
    df = df[["text", "label"]].copy()
    if df[["text", "label"]].isna().any().any():
        raise ValueError("Unexpected missing text or label; inspect the dataset.")
    df["text"] = df["text"].map(clean)
    if not df["label"].isin([0, 1, "0", "1"]).all():
        raise ValueError("Expected binary labels 0 and 1.")
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() > 0].drop_duplicates("text")

    before = len(df)
    if not a.no_filter:
        df = df[df["text"].str.len() >= C.MIN_CHARS]
        print(f"length floor {C.MIN_CHARS} chars: kept {len(df)} of {before} "
              f"({before - len(df)} below cutoff)")

    print("phishing fraction:", round(df["label"].mean(), 4))
    filtered_count = len(df)
    filtered_phishing = int(df["label"].sum())

    df = df.sample(frac=1.0, random_state=C.SPLIT_SEED).reset_index(drop=True)
    n = len(df)
    i1, i2 = int(n * C.TRAIN_FRAC), int(n * (C.TRAIN_FRAC + C.VAL_FRAC))
    parts = {"train": df[:i1], "val": df[i1:i2], "test": df[i2:]}

    suffix = "_nofilter" if a.no_filter else ""
    counts = {}
    for name, part in parts.items():
        cap = C.MAX_TRAIN if name == "train" else C.MAX_TEST
        if cap and len(part) > cap:
            part = part.sample(n=cap, random_state=C.SPLIT_SEED)
        part = part.reset_index(drop=True)
        out = C.DATA / f"{name}{suffix}.csv"
        part.to_csv(out, index=False)
        counts[name] = {"n": len(part), "phishing": int(part["label"].sum()),
                        "benign": int((part["label"] == 0).sum()),
                        "sha256": P.sha256(out)}
        print(f"{name:5s} n={len(part):6d}  phishing {part['label'].mean():.4f}"
              f"  median {int(part['text'].str.len().median()):5d} chars"
              f"  -> {out.name}")

    # Snapshot hashes identify the source even if the dataset changes later.
    info = {
        "dataset": C.DATASET_ID, "revision": (Path(path).parent.name
            if Path(path).parent.parent.name == "snapshots" else C.DATASET_REVISION),
        "source_sha256": P.sha256(path), "source_filename": "texts.json",
        "raw_count": raw_count, "after_cleaning": before,
        "after_filter": filtered_count, "phishing_after_filter": filtered_phishing,
        "minimum_characters": None if a.no_filter else C.MIN_CHARS,
        "split_seed": C.SPLIT_SEED, "split_fractions": [C.TRAIN_FRAC, C.VAL_FRAC, 1-C.TRAIN_FRAC-C.VAL_FRAC],
        "splits": counts, "versions": P.versions()}
    P.write_json(C.DATA / f"data_info{suffix}.json", info)
    if not a.no_filter:
        P.write_json(C.RESULTS / "data_info.json", info)


if __name__ == "__main__":
    main()
