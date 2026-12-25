"""TF-IDF + logistic regression baseline.

Its job is to check that the transformer earns its extra cost. Regularisation
strength C is chosen on the validation set only.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.classifier.metrics import macro_f1

C_GRID = (0.3, 1.0, 3.0, 10.0, 30.0)


def build_pipeline(C: float) -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ]
    )
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    return Pipeline([("features", features), ("clf", clf)])


def train_baseline(train_texts, train_labels, val_texts, val_labels) -> tuple[Pipeline, dict]:
    """Fit one pipeline per C, keep the one with the best validation macro F1."""
    best_model, best_score, scores = None, -1.0, {}
    for C in C_GRID:
        model = build_pipeline(C).fit(train_texts, train_labels)
        score = macro_f1(val_labels, model.predict(val_texts))
        scores[C] = score
        if score > best_score:
            best_model, best_score = model, score
    best_C = max(scores, key=scores.get)
    return best_model, {"best_C": best_C, "val_macro_f1_by_C": scores}


def decision_logits(model: Pipeline, texts) -> np.ndarray:
    """Logits for a fitted pipeline. For the binary case sklearn returns a single
    score; expand it to two columns so the code path is the same as for 6 classes."""
    scores = model.decision_function(texts)
    if scores.ndim == 1:
        scores = np.stack([-scores / 2.0, scores / 2.0], axis=1)
    return scores
