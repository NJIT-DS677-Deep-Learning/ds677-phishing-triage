"""Create the report figures from the corrected experiment outputs."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
import evaluate as E
import provenance as P
from compare import main as compare_results, load_scores

NAMES = ["keyword rules", "tfidf + logreg", "bert-finetuned-phishing"]
LABELS = ["Keyword rules", "TF-IDF + LR", "BERT"]
COLORS = ["#228577", "#d47836", "#3267a8"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig1_headline():
    tab = pd.read_csv(C.RESULTS / "claim_table.csv").set_index("system").loc[NAMES]
    fig, ax = plt.subplots(figsize=(6, 2.5))
    bars = ax.barh(LABELS, 100 * tab["fpr"], color=COLORS)
    for bar, fpr, recall in zip(bars, tab["fpr"], tab["recall"]):
        ax.text(100*fpr + 0.7, bar.get_y() + bar.get_height()/2,
                f"{100*fpr:.2f}% (recall {100*recall:.2f}%)", va="center", fontsize=9)
    ax.axvline(5, color="gray", linestyle="--", linewidth=1)
    ax.axvline(20, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("False positive rate (%)")
    ax.set_title("Test curve: target recall at least 95%")
    ax.set_xlim(0, max(60, 100*tab["fpr"].max()+30))
    ax.invert_yaxis()
    save(fig, "fig1_fpr_at_recall.png")


def fig2_tradeoff():
    y = pd.read_csv(C.DATA / "test.csv")["label"].to_numpy()
    grid = np.linspace(0.5, 0.995, 60)
    fig, ax = plt.subplots(figsize=(6, 3))
    for name, label, color in zip(("keyword", "tfidf", "bert"), LABELS, COLORS):
        scores = load_scores(f"scores_{name}_test.npy", len(y))
        fpr = [100*E.fpr_at_recall(y, scores, t)["fpr"] for t in grid]
        ax.plot(100*grid, fpr, label=label, color=color)
    ax.axvline(95, color="gray", linestyle="--")
    ax.set_xlabel("Target recall (%)")
    ax.set_ylabel("False positive rate (%)")
    ax.set_title("Test-set operating points")
    # A symmetric logarithmic scale displays zero and very small rates.
    ax.set_yscale("symlog", linthresh=0.1)
    ax.legend()
    ax.grid(alpha=0.25)
    save(fig, "fig2_tradeoff.png")


def fig3_anchor():
    a = P.read_json(C.RESULTS / "replication_anchor.json")
    keys = ["accuracy", "precision", "recall", "false_positive_rate"]
    labels = ["Accuracy", "Precision", "Recall", "FPR"]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    x = np.arange(len(keys))
    card = [100*a["card"][k] for k in keys]
    observed = [100*a["observed"][k] for k in keys]
    ax.bar(x-0.18, card, width=0.36, color="#888888", label="Model card")
    ax.bar(x+0.18, observed, width=0.36, color=COLORS[2], label="Email-like test set")
    ax.set_ylim(0, 110)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Percent")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
    save(fig, "fig3_replication_anchor.png")


def fig4_perturbation():
    # Only plot the planned sweep and verified results from the current run.
    expected = [("none", 0.0)] + [(k, s)
                for k in ("synonym", "obfuscate", "dropkw") for s in C.PERT_STRENGTHS]
    paths = [C.RESULTS / f"pert_{k}_{s:g}.json" for k, s in expected]
    out = C.FIG / "fig4_perturbation.png"
    if not all(p.exists() for p in paths):
        out.unlink(missing_ok=True)
        print("Robustness sweep incomplete; figure not generated.")
        return
    rows = [P.read_json(p) for p in paths]
    for row, (kind, strength) in zip(rows, expected):
        if (row["kind"], row["strength"], row["seed"]) != (kind, strength, C.PERT_SEED):
            raise ValueError("Unexpected robustness configuration.")
        if (row["threshold_selected_on"] != "val"
            or row["bert_run_sha256"] != P.sha256(C.RESULTS / "bert_run.json")
            or row["baseline_run_sha256"] != P.sha256(C.RESULTS / "baseline_thresholds.json")
            or row["sample_seed"] != C.SPLIT_SEED or row["sample_cap"] != C.PERT_SAMPLE
            or row["n"] != rows[0]["n"]):
            raise ValueError("Robustness results are not from the same calibrated run.")
    df = pd.DataFrame(rows)
    base = df[df["kind"] == "none"]
    fig, axes = plt.subplots(1, 3, figsize=(8, 3), sharey=True)
    for ax, kind, title in zip(axes, ("synonym", "obfuscate", "dropkw"),
                              ("Synonym substitution", "Character changes", "Keyword removal")):
        d = pd.concat([base, df[df["kind"] == kind]]).sort_values("strength")
        ax.plot(d["strength"], 100*d["recall_bert"], "o-", color=COLORS[2], label="BERT")
        ax.plot(d["strength"], 100*d["recall_keyword"], "o-", color=COLORS[0], label="Keyword")
        ax.set_ylim(0, 102)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Strength")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Recall (%)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Fixed validation thresholds; phishing-only sample", fontsize=11)
    save(fig, "fig4_perturbation.png")


def fig5_frozen_thresholds():
    tab = pd.read_csv(C.RESULTS / "validation_threshold_test.csv").set_index("system").loc[NAMES]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, column, label in zip(axes, ("recall", "fpr"), ("Recall (%)", "False positive rate (%)")):
        ax.barh(LABELS, 100*tab[column], color=COLORS)
        for i, val in enumerate(tab[column]):
            ax.text(100*val + 0.6, i, f"{100*val:.2f}%", va="center", fontsize=9)
        ax.set_xlim(0, 115)
        ax.set_xlabel(label)
        ax.invert_yaxis()
    fig.suptitle("Test performance using validation-selected thresholds", fontsize=11)
    save(fig, "fig5_validation_thresholds.png")


if __name__ == "__main__":
    compare_results()
    fig1_headline()
    fig2_tradeoff()
    fig3_anchor()
    fig4_perturbation()
    fig5_frozen_thresholds()
