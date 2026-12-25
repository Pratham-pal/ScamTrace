# Classifier results (test sets)

## Step 1: spam vs legitimate (UCI SMS Spam Collection)

| Model | Macro F1 (95% CI) | Macro precision | Macro recall | ECE before scaling | ECE after scaling | Latency ms/msg |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.980 (0.963 to 0.994) | 0.980 | 0.980 | 0.155 | 0.005 | 1.62 |
| DistilBERT | 0.977 (0.957 to 0.993) | 0.974 | 0.979 | 0.008 | 0.008 | 24.37 |

n_test = 758 (CI resamples messages).

Spam-class precision / recall:

| Model | Precision | Recall |
|---|---|---|
| TF-IDF + logistic regression | 0.964 | 0.964 |
| DistilBERT | 0.953 | 0.964 |

## Step 2: scam type, 6 classes (synthetic scams, template-held-out split)

| Model | Macro F1 (95% CI) | Macro precision | Macro recall | ECE before scaling | ECE after scaling | Latency ms/msg |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.695 (0.458 to 0.819) | 0.728 | 0.718 | 0.207 | 0.082 | 2.26 |
| DistilBERT | 0.810 (0.598 to 0.924) | 0.873 | 0.821 | 0.134 | 0.100 | 11.59 |

n_test = 518 messages from 86 templates (CI resamples templates, not messages, because messages from one template are near-identical).

False-positive rate on legitimate messages (lower is better):

| Legitimate source | n | Baseline | DistilBERT |
|---|---|---|---|
| synthetic_bank | 75 | 0.373 | 0.493 |
| uci_ham | 68 | 0.000 | 0.000 |

DistilBERT per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| fake_kyc | 0.714 | 1.000 | 0.833 | 75 |
| refund | 1.000 | 1.000 | 1.000 | 75 |
| job_offer | 1.000 | 0.573 | 0.729 | 75 |
| upi_collect | 0.524 | 1.000 | 0.688 | 75 |
| other_scam | 1.000 | 0.613 | 0.760 | 75 |
| legitimate | 1.000 | 0.741 | 0.851 | 143 |

## Transfer check: binary UCI models applied to payment-scam messages

Test messages: 518 (72% payment scams). Positive = predicted spam.

| Model | Recall on payment scams | FPR on synthetic bank messages | FPR on UCI ham |
|---|---|---|---|
| baseline | 0.736 | 0.600 | 0.000 |
| distilbert | 1.000 | 0.827 | 0.000 |
