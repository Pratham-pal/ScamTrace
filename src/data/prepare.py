"""Build the processed datasets for the two classifier tasks.

    python -m src.data.prepare

Outputs (data/processed/):
    binary_{train,val,test}.csv   UCI SMS Spam Collection, spam vs legitimate
    type_{train,val,test}.csv     6-class scam type (synthetic scams + hard-negative
                                  bank messages + a sample of UCI ham)
    data_summary.json             counts per split / class, leakage checks

Leakage controls (see README, "Preventing data leakage"):
    * exact and near duplicates removed from the real (UCI) data before splitting
    * synthetic messages are split BY TEMPLATE, never by message, so a template
      never appears on both sides of a split
    * stratified 70/15/15 split; the test set is only used for final reporting
"""
from __future__ import annotations

import io
import json
import random
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src.data.templates import LABELS, generate_synthetic
from src.entities.extract import clean_text, mask_entities

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SEED = 42
NEAR_DUP_THRESHOLD = 0.90
UCI_HAM_IN_TYPE_TASK = 450  # legitimate-class messages taken from UCI ham


# --------------------------------------------------------------------------- #
# UCI SMS Spam Collection
# --------------------------------------------------------------------------- #

def download_uci() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    target = RAW / "SMSSpamCollection"
    if target.exists():
        return target
    print(f"Downloading {UCI_URL}")
    with urlopen(UCI_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        target.write_bytes(zf.read("SMSSpamCollection"))
    return target


def load_uci() -> pd.DataFrame:
    path = download_uci()
    df = pd.read_csv(path, sep="\t", header=None, names=["tag", "text"], encoding="utf-8")
    df["text"] = df["text"].astype(str).map(clean_text)
    df["label"] = (df["tag"] == "spam").astype(int)  # 1 = spam
    return df[["text", "label"]]


def remove_duplicates(df: pd.DataFrame, threshold: float = NEAR_DUP_THRESHOLD) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates, then near duplicates (TF-IDF cosine >= threshold
    on entity-masked text). The first occurrence is kept."""
    n0 = len(df)
    df = df.assign(_key=df["text"].str.lower()).drop_duplicates("_key").drop(columns="_key")
    n_exact = n0 - len(df)
    df = df.reset_index(drop=True)

    masked = df["text"].map(mask_entities)
    X = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, dtype=np.float32).fit_transform(masked)

    keep = np.ones(len(df), dtype=bool)
    chunk = 400
    for start in range(0, len(df), chunk):
        sims = (X[start:start + chunk] @ X.T).toarray()
        for local_i in range(sims.shape[0]):
            i = start + local_i
            if not keep[i]:
                continue
            # Anything LATER than i that is too similar to a kept message is dropped.
            dup_idx = np.where(sims[local_i, i + 1:] >= threshold)[0] + i + 1
            keep[dup_idx] = False
    n_near = int((~keep).sum())
    out = df[keep].reset_index(drop=True)
    return out, {"start": n0, "exact_duplicates_removed": n_exact, "near_duplicates_removed": n_near, "final": len(out)}


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #

def stratified_split(df: pd.DataFrame, label_col: str = "label", seed: int = SEED):
    """70/15/15 stratified split by message."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df[label_col], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest[label_col], random_state=seed)
    return train, val, test


def group_split(df: pd.DataFrame, seed: int = SEED):
    """70/15/15 split of the 6-class data, by template within each (class, source).

    Every message with the same `template_id` lands in the same split."""
    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    # Stratify by (label, source) so the hard-negative bank templates and the
    # UCI ham messages are each split 70/15/15 on their own.
    for (label, source), part in df.groupby(["label", "source"]):
        groups = sorted(part["template_id"].unique())
        rng.shuffle(groups)
        n = len(groups)
        n_val = n_test = max(1, round(0.15 * n))
        for g in groups[:n_test]:
            assignment[g] = "test"
        for g in groups[n_test:n_test + n_val]:
            assignment[g] = "val"
        for g in groups[n_test + n_val:]:
            assignment[g] = "train"
    split = df["template_id"].map(assignment)
    return (
        df[split == "train"].reset_index(drop=True),
        df[split == "val"].reset_index(drop=True),
        df[split == "test"].reset_index(drop=True),
    )


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #

def build() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # ---- Task 1: binary, UCI ------------------------------------------------
    uci_raw = load_uci()
    uci, dedup_stats = remove_duplicates(uci_raw)
    summary["uci_dedup"] = dedup_stats
    b_train, b_val, b_test = stratified_split(uci)
    for name, part in (("train", b_train), ("val", b_val), ("test", b_test)):
        part.to_csv(PROCESSED / f"binary_{name}.csv", index=False)
    summary["binary"] = {
        n: {"rows": len(p), "spam": int(p["label"].sum()), "legitimate": int((p["label"] == 0).sum())}
        for n, p in (("train", b_train), ("val", b_val), ("test", b_test))
    }
    assert not (set(b_train["text"].str.lower()) & set(b_test["text"].str.lower())), "binary leakage"

    # ---- Task 2: scam type, synthetic + UCI ham -----------------------------
    synthetic = pd.DataFrame(generate_synthetic())
    synthetic["text"] = synthetic["text"].map(clean_text)
    ham = uci[uci["label"] == 0].sample(n=UCI_HAM_IN_TYPE_TASK, random_state=SEED).reset_index(drop=True)
    ham = pd.DataFrame(
        {
            "text": ham["text"],
            "label": "legitimate",
            "source": "uci_ham",
            "template_id": [f"uci_ham_{i:04d}" for i in range(len(ham))],  # each message is its own group
        }
    )
    typed = pd.concat([synthetic, ham], ignore_index=True)
    typed = typed.drop_duplicates("text").reset_index(drop=True)

    # UCI ham rows have one group each, so they are split at random inside the
    # same procedure (a group of one can never leak).
    t_train, t_val, t_test = group_split(typed)
    for name, part in (("train", t_train), ("val", t_val), ("test", t_test)):
        part.to_csv(PROCESSED / f"type_{name}.csv", index=False)

    # Leakage checks: no template, and no text, on both sides of a split.
    tmpl = [set(p["template_id"]) for p in (t_train, t_val, t_test)]
    texts = [set(p["text"].str.lower()) for p in (t_train, t_val, t_test)]
    for a in range(3):
        for b in range(a + 1, 3):
            assert not (tmpl[a] & tmpl[b]), "template leakage between splits"
            assert not (texts[a] & texts[b]), "text leakage between splits"

    summary["type"] = {
        n: {
            "rows": len(p),
            "templates": int(p["template_id"].nunique()),
            "per_class": {k: int(v) for k, v in p["label"].value_counts().reindex(LABELS).fillna(0).items()},
            "per_source": {k: int(v) for k, v in p["source"].value_counts().items()},
        }
        for n, p in (("train", t_train), ("val", t_val), ("test", t_test))
    }
    summary["leakage_checks"] = "passed (no shared template_id or text between splits)"
    (PROCESSED / "data_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
