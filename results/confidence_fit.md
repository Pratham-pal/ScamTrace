# Confidence model fit (development set, 5-fold cross-validated)

Development cases: 441 {'scam': 143, 'legit': 117, 'scam_ring': 45, 'neutral_ring_scam': 40, 'scam_new': 40, 'legit_decoy': 26, 'neutral_clean_legit': 20, 'neutral_decoy_legit': 10}; decoy rate 0.2 (assumption).

| Feature | Weight |
|---|---|
| clf_logit | 0.521 |
| graph_log_links | 0.484 |
| guidance_top_cosine | -0.303 |
| intercept | -0.645 |

| | Accuracy (CV) | Log-loss (CV) |
|---|---|---|
| Raw classifier (P(scam) >= 0.5) | 0.850 | |
| Logistic regression, classifier logit only | 0.853 | 0.379 |
| Logistic regression, all three features | 0.844 | 0.376 |

Thresholds: t_hi = 0.873, t_lo = 0.686. Out-of-fold: 61.7% of cases accepted at 95.2% accuracy, 31.1% retry band, 7.3% escalated.

Guidance cut-off tau = 0.314 (largest out-of-corpus cosine 0.287, smallest in-corpus 0.341, separable: True).
