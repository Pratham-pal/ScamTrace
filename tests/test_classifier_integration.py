"""Integration tests: need the trained models (python -m src.classifier.train).
They are skipped automatically when the models are not present."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "distilbert_type" / "meta.json").exists(),
    reason="trained model not found; run python -m src.classifier.train",
)


@pytest.fixture(scope="module")
def clf():
    from src.classifier.predict import ScamClassifier

    return ScamClassifier.load("type")


def test_output_is_a_calibrated_distribution(clf):
    out = clf.classify("Your KYC expires today. Pay Rs 10 to kyc-update@examplebank")
    assert set(out["probabilities"]) == set(clf.labels)
    assert abs(sum(out["probabilities"].values()) - 1.0) < 1e-5
    assert 0.0 <= out["confidence"] <= 1.0
    assert out["label"] == max(out["probabilities"], key=out["probabilities"].get)


def test_readme_example_is_fake_kyc(clf):
    text = ("Dear customer, your KYC expires today. Pay Rs 10 to kyc-update@examplebank "
            "or call 90000 00000 to avoid account block.")
    assert clf.classify(text)["label"] == "fake_kyc"


def test_ordinary_transaction_alert_is_legitimate(clf):
    text = "Rs 2,450 debited from A/c XX4321 on 12-03-2026. Avl Bal Rs 18,300. If this was not you, call the number on the back of your card."
    assert clf.classify(text)["label"] == "legitimate"


def test_batching_gives_same_result_as_single(clf):
    texts = ["Win a free iPhone! Click http://claim-prize.xyz now", "See you at lunch tomorrow"]
    batch = clf.predict_proba(texts)
    single = np.stack([clf.predict_proba([t])[0] for t in texts])
    assert np.allclose(batch, single, atol=1e-3)


def test_temperature_does_not_change_the_prediction(clf):
    texts = ["Pay Rs 99 to claim-now@testupi to unlock your prize", "Your EMI will be debited on 05-04-2026"]
    assert (clf.predict_proba(texts, calibrated=True).argmax(1) == clf.predict_proba(texts, calibrated=False).argmax(1)).all()
