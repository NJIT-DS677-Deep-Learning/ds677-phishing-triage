# Phishing email triage: does a fine-tuned BERT cut false positives at equal recall?

DS 677 Deep Learning — Milestone 3  
Ananda Kumar Tanguturi — Individual project

**Draft — based on the verified Google Colab run, 20 December 2026.**  
Interim private repository: https://github.com/at2355-git/ds677-phishing-triage  
Course GitHub repository: [add actual course repository URL]  
Video presentation: [add actual video URL]  
Wulver experiment: pending (access issue); add actual job and log details.

## A. Model and Claim

**Approved claim:** We claim that the fine-tuned classifier `ealvaradob/bert-finetuned-phishing` keeps the false positive rate below 5% at a fixed recall of 0.95, where a keyword rule baseline tuned to the same recall needs more than 20%, and we will test it against that keyword rule baseline on the email subset of the `ealvaradob/phishing-dataset`.

In a banking surveillance project I worked on, employee messages were screened using keyword rules. A false alert meant extra work for the review team. I cannot use the bank's data, so I used a public phishing dataset to examine a similar problem. I am looking at false positive rate rather than just accuracy because a system should not reduce the review workload by simply missing more phishing messages.

The model uses BERT-large-uncased, with 24 Transformer layers, 16 attention heads per layer and a hidden size of 1,024. It has about 335 million parameters. BERT uses bidirectional self-attention to represent words in context [1]. In contrast, a keyword rule uses the presence of particular terms. TF-IDF also uses token features rather than the contextual representations of BERT. The checkpoint in this project was already fine-tuned by its author to detect phishing in URLs, emails, SMS and website HTML using one classifier [2, 3]. This is an application of the existing BERT architecture across input types, rather than a new architecture. I used it for inference and did not fine-tune it myself. My experiment only evaluates the email-like text subset.

The model takes text as input and returns logits for benign and phishing. I use the difference between the phishing and benign logits as the score. Larger scores indicate phishing. Although the architecture supports 512 tokens, I limited the input to 256 tokens for this experiment. This can leave out information in long messages. The demo notebook in `demo/` shows how the model processes text, produces scores and compares its predictions with a simple illustrative keyword rule.

## B. Baseline

The dataset's `texts.json` contains both email and SMS messages [3]. The rows do not have a source field. I used a minimum message length of 200 characters as an approximation for email-like text, not an exact email-only selection. Of 20,137 original rows, 19,999 remained after cleaning and exact-text deduplication. The length filter left 16,077 messages, of which 6,011 were labeled phishing.

I randomly split the filtered data using seed 42. There were 11,253 training messages, 2,412 validation messages and 2,412 test messages. The test set had 910 phishing and 1,502 benign messages.

The keyword baseline learns its terms from the training data using a smoothed log-frequency ratio. It adds the positive weights of the distinct learned keywords in a message. I tried several list sizes and selected 1,000 terms using validation data. With 600 terms, only 92.7% of validation phishing messages contained a learned keyword. With 800 terms, coverage reached 95.9%, but 1,000 terms gave a lower validation false positive rate at the required recall. I also trained a TF-IDF and logistic regression classifier on the training set.

Recall is the number of detected phishing messages divided by the number of phishing messages. The false positive rate is the number of benign messages flagged divided by the number of benign messages.

For each classifier, I chose the highest threshold on validation data that achieved at least 95% recall. I then applied the threshold unchanged to test.

| System | Test recall | Test FPR | False positives | Accuracy |
|---|---:|---:|---:|---:|
| Keyword rules | 95.60% | 44.27% | 665 | 70.77% |
| TF-IDF + logistic regression | 95.71% | 0.53% | 8 | 98.05% |
| BERT | 96.81% | 0.00% | 0 | 98.80% |

![Test performance at validation-selected thresholds](fig/fig1_validation_thresholds.png)

Figure 1. Actual test performance at thresholds selected using validation data.

I also evaluated the condition in the approved claim directly by reading each test score curve at its highest threshold with recall at least 95%. This second comparison is descriptive because it uses the test labels to pick the thresholds. All three classifiers reached 95.05% recall at these points. Their FPRs were 42.68% (keyword), 0.33% (TF-IDF) and 0.00% (BERT).

![FPR on the test curve](fig/fig2_fpr_at_recall.png)

Figure 2. Descriptive comparison at the same test recall, not the operating thresholds selected on validation.

## C. Replication Anchor

The model card lists accuracy, precision, recall and false positive rate [2]. To compare with these numbers, I used the normal binary classifier decision, a logit margin of zero, rather than the threshold selected at 95% recall.

| Metric | Model card | My test set |
|---|---:|---:|
| Accuracy | 97.17% | 99.67% |
| Precision | 96.58% | 99.56% |
| Recall | 96.70% | 99.56% |
| FPR | 2.49% | 0.27% |

![Model-card comparison](fig/fig3_replication_anchor.png)

Figure 3. Model-card results compared with the default decision on the current test set.

My results are better on all four measures, but the test population is different. The public checkpoint was fine-tuned using the same dataset source. I do not know whether the original training partition included messages in my test split. This is a possible source of overlap and limits the interpretation of the high scores. The result is a comparison with the card, not an exact replication or proof of data leakage.

## D. Perturbation Study

I used the same random sample of 500 phishing messages from the test set for all conditions. I compared the clean messages with the original three text-change categories: synonym substitution, character changes and keyword removal. Each was tested at two levels of change. The validation thresholds for the keyword baseline and BERT remained fixed in every condition. Since this sample contains only phishing messages, it measures recall, not false positive rate.

![Recall under the different perturbation conditions](fig/fig4_perturbation.png)

Figure 4. Recall on the same 500-message positive sample, using fixed validation thresholds.

On the unmodified sample, the keyword baseline had 95.6% recall and BERT had 97.0%. At full strength, keyword removal reduced recall to 5.6% for the keyword baseline and 94.2% for BERT. Character obfuscation reduced recall to 16.2% and 95.2%, respectively. Synonym substitution had little effect, with recall of 96.0% for the keyword baseline and 97.4% for BERT. This suggests that, in these tests, the keyword baseline was particularly sensitive to changes affecting its learned vocabulary. BERT was less sensitive, but its recall fell below the 95% target in one condition. I cannot assume that every edit preserved the meaning of a message, or that modifying a message makes it independent of the model's training data.

The Colab experiment ran on a Tesla T4. The BERT validation and test inference stage took about 281 seconds, including loading. The robustness and figure stage took about 251 seconds. These are elapsed times for those stages, not a controlled timing benchmark.

[Add the actual Wulver batch job ID, environment, logs and results here after running it. Retain the Colab environment description.]

## E. Analysis and Outlook

Both numerical parts of the approved claim hold in the descriptive comparison. At 95.05% recall, BERT had no false positives on this sample, while the keyword baseline flagged 42.68% of benign messages. Using the thresholds chosen on validation, the two classifiers still met the recall target and the FPR conditions.

I consider the claim supported on this dataset, but not established for independent messages. The possible overlap between my test set and the model's original training data is the main limitation. Zero false positives in 1,502 benign test messages does not mean that the model has a zero false positive rate in actual use. The perturbation study suggests that BERT is less dependent on the exact learned keywords than the keyword baseline. However, the study only used phishing messages, so it does not establish the false positive rate after text changes or resolve the overlap question. BERT also fell below the required recall in the keyword removal test.

The traditional TF-IDF classifier performed surprisingly well. With validation-selected thresholds it flagged only eight benign messages, compared with 665 for the keyword classifier. It is much smaller than BERT. Before recommending a BERT model for actual surveillance, I would compare both on a separate, independently collected set of messages and measure review workload, latency and the types of missed messages. A practical next experiment would be to study whether a smaller model can retain the advantages observed here without the cost of the large checkpoint.

## References and assistance

1. Devlin et al. (2019), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. https://arxiv.org/abs/1810.04805
2. Model card: https://huggingface.co/ealvaradob/bert-finetuned-phishing/tree/fa8fb73a007174c410ab7160d4e4c6e6b8d998d4
3. Dataset card: https://huggingface.co/datasets/ealvaradob/phishing-dataset/tree/55caf9af01ae498d68ff44886ff69a4b165eb54b

I used ChatGPT to review the experimental design, correct the code and check the results, and to help revise the report. [Include the complete relevant AI assistance conversations and any other required acknowledgments before submission.]
