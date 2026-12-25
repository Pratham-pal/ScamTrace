"""Inference with a trained, calibrated DistilBERT classifier.

    from src.classifier.predict import ScamClassifier
    clf = ScamClassifier.load("type")
    clf.classify("Your KYC expires today ...")
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.classifier.metrics import softmax

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"


class ScamClassifier:
    def __init__(self, model, tokenizer, meta: dict, device: torch.device):
        self.model, self.tokenizer, self.meta, self.device = model, tokenizer, meta, device
        self.labels: list[str] = meta["labels"]
        self.temperature: float = float(meta["temperature"])
        self.max_len: int = int(meta.get("max_len", 128))

    @classmethod
    def load(cls, task: str = "type", model_dir: Path | None = None) -> "ScamClassifier":
        model_dir = Path(model_dir) if model_dir else MODELS / f"distilbert_{task}"
        if not (model_dir / "meta.json").exists():
            raise FileNotFoundError(
                f"No trained model at {model_dir}. Run: python -m src.classifier.train --task {task}"
            )
        meta = json.loads((model_dir / "meta.json").read_text())
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
        return cls(model, tokenizer, meta, device)

    @torch.no_grad()
    def logits(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(
                texts[i:i + batch_size], truncation=True, max_length=self.max_len,
                padding=True, return_tensors="pt",
            ).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                out.append(self.model(**enc).logits.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)))

    def predict_proba(self, texts: list[str], calibrated: bool = True) -> np.ndarray:
        return softmax(self.logits(texts), self.temperature if calibrated else 1.0)

    def classify(self, text: str) -> dict:
        probs = self.predict_proba([text])[0]
        top = int(probs.argmax())
        return {
            "label": self.labels[top],
            "confidence": float(probs[top]),
            "probabilities": {name: float(p) for name, p in zip(self.labels, probs)},
        }
