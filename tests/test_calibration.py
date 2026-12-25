import numpy as np

from src.classifier.calibrate import fit_temperature
from src.classifier.metrics import (
    bootstrap_ci,
    expected_calibration_error,
    macro_f1,
    softmax,
)


def _overconfident_logits(n=3000, k=3, seed=0):
    """Model that is right ~75% of the time but always very confident."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    pred = np.where(rng.random(n) < 0.75, y, (y + 1) % k)
    logits = np.full((n, k), 0.0)
    logits[np.arange(n), pred] = 8.0  # ~99.9% confidence
    return logits, y


def test_temperature_scaling_reduces_ece_and_keeps_argmax():
    logits, y = _overconfident_logits()
    t = fit_temperature(logits, y)
    assert t > 1.0  # overconfident model must be softened
    before = expected_calibration_error(softmax(logits), y)
    after = expected_calibration_error(softmax(logits, t), y)
    assert after < before
    assert after < 0.03
    assert (softmax(logits, t).argmax(1) == logits.argmax(1)).all()


def test_temperature_close_to_one_when_already_calibrated():
    rng = np.random.default_rng(1)
    n, k = 5000, 3
    logits = rng.normal(size=(n, k)) * 2
    probs = softmax(logits)
    y = np.array([rng.choice(k, p=p) for p in probs])  # labels drawn from the model's own probabilities
    assert 0.85 < fit_temperature(logits, y) < 1.15


def test_ece_zero_for_perfect_confident_predictions():
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert expected_calibration_error(probs, [0, 1, 0]) == 0.0


def test_cluster_bootstrap_is_wider_than_message_bootstrap_for_clustered_errors():
    # 20 templates x 25 near-identical messages; whole templates are right or wrong.
    from src.classifier.metrics import cluster_bootstrap_ci

    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(20), 25)
    y = rng.integers(0, 2, len(groups))
    wrong_template = rng.random(20) < 0.25
    pred = np.where(wrong_template[groups], 1 - y, y)
    plain = bootstrap_ci(macro_f1, y, pred, n_resamples=300, seed=1)
    clustered = cluster_bootstrap_ci(macro_f1, y, pred, groups, n_resamples=300, seed=1)
    assert (clustered[1] - clustered[0]) > 1.5 * (plain[1] - plain[0])


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    pred = np.where(rng.random(400) < 0.9, y, 1 - y)
    lo, hi = bootstrap_ci(macro_f1, y, pred, n_resamples=300, seed=3)
    assert lo <= macro_f1(y, pred) <= hi
    assert 0 < hi - lo < 0.2
