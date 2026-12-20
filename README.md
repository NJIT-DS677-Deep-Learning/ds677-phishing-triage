# Phishing email triage: does a fine-tuned BERT cut false positives at equal recall?

> **Claim.** We claim that the fine-tuned classifier `ealvaradob/bert-finetuned-phishing` keeps the false positive rate below 5% at a fixed recall of 0.95, where a keyword rule baseline tuned to the same recall needs more than 20%, and we will test it against that keyword rule baseline on the email subset of the `ealvaradob/phishing-dataset`.

DS 677 Deep Learning, Fall 2026 — Ananda Kumar Tanguturi
Industry Application track (individual project)

**Status (20 December 2026):** The complete experiment and demo ran successfully in Google Colab using a Tesla T4 GPU. The experiment outputs, figures, and logs are saved under `experiments/colab/`. A private interim repository was created at https://github.com/at2355-git/ds677-phishing-triage. I have not yet been invited to the course organization. I was unable to establish a Wulver session: SSH returned access denied after Duo authentication, and Open OnDemand reported that my account was not assigned to the application. The Wulver job, course repository, final PDF and video are still pending. The root `results/` folder is intentionally empty for a separate fresh Wulver run.

## Motivation

I worked on a banking surveillance project that used keyword rules to flag messages for review. A false alert meant extra work for the review team. Since I cannot use bank data, I am using public phishing messages to study a similar classification problem. My question is whether a BERT classifier can reduce false positives while maintaining a high recall.

## Approach

- Model: [fine-tuned BERT](https://huggingface.co/ealvaradob/bert-finetuned-phishing).
- Data: [phishing dataset](https://huggingface.co/datasets/ealvaradob/phishing-dataset). The text file contains email and SMS messages. I use a 200-character cutoff as an approximation for email-like messages.
- Baselines: weighted keyword classifier and TF-IDF with logistic regression.
- Split: 70/15/15, after cleaning and removing exact duplicate text; random seed 42. BERT uses at most 256 tokens per message.
- The keyword list is learned on training data. Each system's operational threshold is selected using validation data at a recall target of 0.95.
- The descriptive test-curve comparison uses test labels to find an operating point at or above 95% recall. The frozen-threshold comparison instead evaluates the actual recall and FPR on test using the validation thresholds. These are different comparisons.
- The robustness study uses the same sample of up to 500 positive messages and the frozen validation thresholds. It measures recall. Changes to the message text do not guarantee unchanged meaning or independence from the checkpoint's training data.

## Colab results

The test set contains 910 phishing and 1,502 benign messages. At thresholds selected on validation data:

| Model | Test recall | Test FPR | False positives |
|---|---:|---:|---:|
| Keyword rules | 95.60% | 44.27% | 665 |
| TF-IDF + logistic regression | 95.71% | 0.53% | 8 |
| Fine-tuned BERT | 96.81% | 0.00% | 0 |

On the descriptive test curve, at 95.05% recall, the respective FPRs are 42.68%, 0.33%, and 0.00%. The numerical claim holds on this sample, but the checkpoint may have trained on messages in my test split. These results do not establish performance on independent data. The robustness test and demo also completed. See [draft report](report/report_draft.md) and [verification notes](experiments/colab/VERIFICATION.md).

## Running on a local machine or allocated compute node

Use a Python environment with the required libraries.

```bash
python -m pip install -r requirements.txt
python src/prepare_data.py
python src/baselines.py
python src/run_model.py
python src/compare.py
bash run_sweep.sh
```

The BERT step downloads a large pretrained checkpoint and scores both validation and test sets. It does not fine-tune BERT. On Wulver, use the batch jobs below instead of running compute on a login node. The demo notebook is separate; its saved outputs are from the completed Colab execution.

## Wulver (not yet executed)

Use the actual account and course environment path from your NJIT provisioning information. The placeholders below must be replaced. Do not run the computational pipeline on the login node.

```bash
# From the project root, after uploading the project:
export WULVER_ACCOUNT="YOUR_ACTUAL_COURSE_ACCOUNT"
export DS677_ENV="/course/2026/summer/ds/677/ikoutis/YOUR_UCID/envs/ds677"
mkdir -p experiments/wulver/logs
sbatch --account="$WULVER_ACCOUNT" experiments/wulver/run_prepare.sbatch
```

Check the clean job log and completion status. Only after it succeeds:

```bash
sbatch --account="$WULVER_ACCOUNT" experiments/wulver/run_perturbation.sbatch
```

The array covers the seven configurations from the original study, one at a time. The batch settings follow the saved course guide; verify actual account, environment, partition access and time limit on Wulver. The checkpoint and dataset must be accessible or cached in the course directory. Run figure generation on an allocated compute node or locally after copying the results and data needed for the charts.

Keep the actual logs in `experiments/wulver/logs/`. Do not mix the Colab outputs with the Wulver outputs. Raw data, per-message score arrays and the learned keyword list are retained outside the repository. The private interim repository is not a substitute for the required course organization repository.

## Outputs

- `results/data_info.json`: data counts, source and split fingerprints, software versions.
- `results/baselines.csv`: baseline validation/test performance.
- `results/bert_val.json` and `bert_test.json`: BERT at the same validation threshold.
- `results/claim_table.csv`: descriptive test curve.
- `results/validation_threshold_test.csv`: test results at validation-selected thresholds.
- `results/replication_anchor.json`: comparison with model-card values.
- `results/verdict.json`: numerical outcomes and the training-overlap limitation.
- `results/pert_*.json`: robustness results from this calibrated run.
- `report/fig/`: generated charts.

The model and dataset cards identify the same dataset source for training. Exact overlap with my test split is unknown. A separate dataset would be needed to evaluate generalization more confidently. The verified Colab aggregate metrics and run metadata are under `experiments/colab/results/`. The complete private Colab archive also contains the per-message scores and learned keyword list used for verification. Those files are not included in this repository. Keep the recorded Colab results separate from new Wulver runs. The root results directory is for new execution.

## Sources and AI assistance

- Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
- [Model card](https://huggingface.co/ealvaradob/bert-finetuned-phishing).
- [Dataset card](https://huggingface.co/datasets/ealvaradob/phishing-dataset).

ChatGPT was used to review the experimental methodology and help correct the code and documentation. Before submission, I will include the relevant conversation transcripts and credit any other assistance as required by the course syllabus. This working copy is not the final submission.
