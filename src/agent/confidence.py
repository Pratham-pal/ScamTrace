"""Learned confidence (README section 6).

The score combines three signals; a small logistic regression learns the weights on
development data, so they are not chosen by hand:

    x1  logit of the classifier's scam probability   (1 - P(legitimate), calibrated)
    x2  log(1 + number of earlier cases linked through the graph)
    x3  strength of retrieved guidance: top-1 embedding cosine for the search query

    P(scam)    = sigmoid(w . x + b)
    confidence = max(P(scam), 1 - P(scam))        # in [0.5, 1]

Two thresholds, chosen on the development set and frozen before the test set is touched
(see evaluation/fit_confidence.py):

    confidence >= t_hi            return the verdict
    t_lo <= confidence < t_hi     rewrite the query and search again (up to 2 retries)
    confidence < t_lo             escalate to a human

`tau_guidance` is a separate cut-off on the top embedding cosine: below it, retrieved
passages are treated as "no relevant guidance" and are not cited.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIDENCE_PATH = ROOT / "models" / "confidence.json"
FEATURES = ["clf_logit", "graph_log_links", "guidance_top_cosine"]
LOGIT_CLIP = 7.0


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def features(p_scam: float, n_linked: int, guidance_top: float | None) -> list[float]:
    p = min(max(p_scam, 1e-6), 1 - 1e-6)
    logit = max(-LOGIT_CLIP, min(LOGIT_CLIP, math.log(p / (1 - p))))
    return [logit, math.log1p(n_linked), float(guidance_top) if guidance_top is not None else 0.0]


@dataclass
class ConfidenceModel:
    coef: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    intercept: float = 0.0
    t_hi: float = 0.9
    t_lo: float = 0.7
    tau_guidance: float = 0.31
    link_types: tuple[str, ...] = ("phone", "upi", "url")
    meta: dict = field(default_factory=dict)

    def p_scam(self, p_scam_clf: float, n_linked: int, guidance_top: float | None) -> float:
        x = features(p_scam_clf, n_linked, guidance_top)
        return _sigmoid(sum(w * v for w, v in zip(self.coef, x)) + self.intercept)

    def confidence(self, p_scam: float) -> float:
        return max(p_scam, 1.0 - p_scam)

    def decide(self, confidence: float) -> str:
        """'accept', 'retry' or 'escalate'."""
        if confidence >= self.t_hi:
            return "accept"
        if confidence >= self.t_lo:
            return "retry"
        return "escalate"

    def guidance_is_relevant(self, top_cosine: float | None) -> bool:
        return top_cosine is not None and top_cosine >= self.tau_guidance

    # -- persistence -------------------------------------------------------- #
    def to_dict(self) -> dict:
        return {
            "features": FEATURES, "coef": self.coef, "intercept": self.intercept,
            "t_hi": self.t_hi, "t_lo": self.t_lo, "tau_guidance": self.tau_guidance,
            "link_types": list(self.link_types), "meta": self.meta,
        }

    def save(self, path: Path = CONFIDENCE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CONFIDENCE_PATH) -> "ConfidenceModel":
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m evaluation.fit_confidence")
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("features") != FEATURES:
            raise ValueError(f"feature mismatch in {path}: {d.get('features')} != {FEATURES}")
        return cls(d["coef"], d["intercept"], d["t_hi"], d["t_lo"], d["tau_guidance"],
                   tuple(d["link_types"]), d.get("meta", {}))
