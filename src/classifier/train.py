"""Fine-tune DistilBERT for the two classification tasks.

    python -m src.classifier.train --task binary
    python -m src.classifier.train --task type
    python -m src.classifier.train --task all

* class-weighted cross-entropy (weights from TRAIN class counts)
* the best epoch is chosen on validation macro F1
* temperature scaling is fitted on validation logits
* the TEST set is never read here
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.classifier.calibrate import fit_temperature
from src.classifier.metrics import expected_calibration_error, macro_f1, softmax
from src.data.templates import LABELS

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
BASE_MODEL = "distilbert-base-uncased"

TASKS = {
    "binary": {"labels": ["legitimate", "spam"], "label_col": "label", "files": "binary"},
    "type": {"labels": LABELS, "label_col": "label", "files": "type"},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(task: str, split: str) -> tuple[list[str], np.ndarray]:
    cfg = TASKS[task]
    df = pd.read_csv(PROCESSED / f"{cfg['files']}_{split}.csv")
    if task == "binary":
        y = df["label"].astype(int).to_numpy()
    else:
        index = {name: i for i, name in enumerate(cfg["labels"])}
        y = df["label"].map(index).to_numpy()
    return df["text"].astype(str).tolist(), y


class _Encoded(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings, self.labels = encodings, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.encodings.items()}
        item["labels"] = int(self.labels[i])
        return item


def _loader(tokenizer, texts, labels, batch_size, shuffle, max_len):
    enc = tokenizer(texts, truncation=True, max_length=max_len)
    return DataLoader(
        _Encoded(enc, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )


@torch.no_grad()
def collect_logits(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(out)


def train_task(task: str, epochs: int = 4, batch_size: int = 32, lr: float = 3e-5, max_len: int = 128,
               patience: int = 2, seed: int = 42) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = TASKS[task]["labels"]
    out_dir = MODELS / f"distilbert_{task}"
    out_dir.mkdir(parents=True, exist_ok=True)

    x_tr, y_tr = load_split(task, "train")
    x_va, y_va = load_split(task, "val")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id={n: i for i, n in enumerate(labels)},
    ).to(device)

    counts = np.bincount(y_tr, minlength=len(labels)).astype(np.float64)
    weights = torch.tensor(len(y_tr) / (len(labels) * counts), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    train_loader = _loader(tokenizer, x_tr, y_tr, batch_size, True, max_len)
    val_loader = _loader(tokenizer, x_va, y_va, 64, False, max_len)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history, best_f1, best_epoch, bad = [], -1.0, -1, 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            y = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()

        val_logits = collect_logits(model, val_loader, device)
        val_f1 = macro_f1(y_va, val_logits.argmax(1))
        history.append({"epoch": epoch, "train_loss": running / len(train_loader), "val_macro_f1": val_f1})
        print(f"[{task}] epoch {epoch}/{epochs}  loss {history[-1]['train_loss']:.4f}  val macro-F1 {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, best_epoch, bad = val_f1, epoch, 0
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        else:
            bad += 1
            if bad >= patience:
                print(f"[{task}] early stop (no improvement for {patience} epochs)")
                break

    # Reload the best epoch and fit temperature scaling on validation logits.
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    val_logits = collect_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, y_va)
    ece_before = expected_calibration_error(softmax(val_logits), y_va)
    ece_after = expected_calibration_error(softmax(val_logits, temperature), y_va)

    meta = {
        "task": task, "labels": labels, "base_model": BASE_MODEL, "max_len": max_len,
        "temperature": temperature, "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        "val_ece_before": ece_before, "val_ece_after": ece_after,
        "hyperparameters": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed},
        "history": history, "train_seconds": round(time.time() - t0, 1), "device": str(device),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{task}] best epoch {best_epoch}  T={temperature:.3f}  val ECE {ece_before:.4f} -> {ece_after:.4f}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=[*TASKS, "all"], default="all")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    args = ap.parse_args()
    for t in (TASKS if args.task == "all" else [args.task]):
        train_task(t, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
