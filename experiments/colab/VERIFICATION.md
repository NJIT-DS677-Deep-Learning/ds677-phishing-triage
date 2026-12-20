# Colab execution verification

Date: 20 December 2026. Hardware: Tesla T4. Environment: Google Colab, not Wulver.

The uploaded results archive was extracted and passed its ZIP integrity check. All six execution stages had exit code 0, no required output was missing, and all five demo code cells had execution counts with no notebook error output. The demo log has an ignored logging/OutStream shutdown exception after execution, not a failed code cell.

Checks performed using the saved arrays and the earlier CPU data preparation:

- Source and train/validation/test hashes agree with the earlier data preparation. The config used matches the pinned project config.
- All eight recorded score/probability array hashes and the learned keyword list hash match.
- Each of the three operational thresholds is the threshold calculated from validation scores at target recall 0.95.
- Both test comparison tables match independent confusion-count and metric calculations from the arrays and labels.
- The default threshold model-card comparison matches a fresh calculation from the test scores.
- All seven perturbation runs have the same validation thresholds, model revision, split hash and run metadata.
- Recomputed BERT recall from the saved perturbed scores matches all seven JSON files. Keyword recall, edit counts and the fixed sample were also reproduced locally. The unmodified BERT control scores match the original test scores for the selected messages.
- All five exported figures were visually checked.
- The actual data and model revision identifiers, software versions, GPU details and logs are retained in this folder.

This verification recomputes the results from the recorded scores. It is not an independently repeated GPU inference run. The model's original training/test partition is not available, and overlap with the project's test set remains possible.

At the validation-selected thresholds:

| System | TP | FN | FP | TN |
|---|---:|---:|---:|---:|
| Keyword rules | 870 | 40 | 665 | 837 |
| TF-IDF + logistic regression | 871 | 39 | 8 | 1494 |
| BERT | 881 | 29 | 0 | 1502 |

The complete private Colab archive contains the score arrays and learned keyword list used to perform these checks. This repository contains the aggregate results and run metadata, not the arrays or learned list. Colab evidence is kept separate from Wulver evidence. No Wulver job, course repository, GitHub issue or video is claimed to have been completed.
