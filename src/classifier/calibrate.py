"""Temperature scaling (Guo et al., 2017).

One scalar T > 0 divides the logits before the softmax. It is fitted on the
VALIDATION set by minimising negative log-likelihood. It never changes the
predicted class (argmax is unchanged), only how confident the model claims to be.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from src.classifier.metrics import softmax


def fit_temperature(val_logits: np.ndarray, val_labels, bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels)

    def nll(log_t: float) -> float:
        probs = softmax(logits, temperature=float(np.exp(log_t)))
        p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
        return float(-np.log(p).mean())

    result = minimize_scalar(nll, bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded")
    return float(np.exp(result.x))
