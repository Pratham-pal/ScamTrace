"""Evaluate the TF-IDF baseline and DistilBERT on the held-out TEST sets.

    python -m evaluation.run_classifier

Run this once the models have been trained. Writes:
    results/classifier_results.json   everything, machine-readable
    results/classifier_results.md     tables ready to paste into the README

Fairness rules: both models are trained on the same train split, tuned on the
same validation split, calibrated with the same method (temperature scaling fitted
on validation) and scored on the same test split. 95% CIs are percentile
bootstrap intervals over test messages (1000 resamples).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.classifier.baseline import decision_logits, train_baseline
from src.classifier.calibrate import fit_temperature
from src.classifier.metrics import (
    bootstrap_ci,
    cluster_bootstrap_ci,
    expected_calibration_error,
    macro_f1,
    macro_scores,
    softmax,
)
from src.classifier.predict import ScamClassifier
from src.classifier.train import TASKS, load_split
from src.data.templates import LABELS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"


def score_model(name: str, val_logits, y_val, test_logits, y_test, extra_latency_ms=None, groups=None) -> dict:
    """Metrics on the test set, with and without temperature scaling.

    If `groups` (template ids) is given, the CI resamples templates, not messages."""
    T = fit_temperature(val_logits, y_val)
    raw, cal = softmax(test_logits), softmax(test_logits, T)
    pred = test_logits.argmax(1)
    if groups is None:
        lo, hi = bootstrap_ci(macro_f1, y_test, pred)
    else:
        lo, hi = cluster_bootstrap_ci(macro_f1, y_test, pred, groups)
    out = {
        "model": name,
        **macro_scores(y_test, pred),
        "macro_f1_ci95": [lo, hi],
        "temperature": T,
        "ece_uncalibrated": expected_calibration_error(raw, y_test),
        "ece_calibrated": expected_calibration_error(cal, y_test),
        "accuracy": float((pred == y_test).mean()),
        "n_test": int(len(y_test)),
    }
    if extra_latency_ms is not None:
        out["latency_ms_per_message"] = extra_latency_ms
    return out


def per_class(y_true, y_pred, labels) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(labels)), zero_division=0)
    return {
        labels[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
        for i in range(len(labels))
    }


def run_task(task: str) -> dict:
    labels = TASKS[task]["labels"]
    x_tr, y_tr = load_split(task, "train")
    x_va, y_va = load_split(task, "val")
    x_te, y_te = load_split(task, "test")

    # ---- baseline ---------------------------------------------------------
    t0 = time.perf_counter()
    base, base_info = train_baseline(x_tr, y_tr, x_va, y_va)
    base_val, base_test = decision_logits(base, x_va), decision_logits(base, x_te)
    t1 = time.perf_counter()
    groups = pd.read_csv(PROCESSED / "type_test.csv")["template_id"].to_numpy() if task == "type" else None
    base_res = score_model("TF-IDF + logistic regression", base_val, y_va, base_test, y_te, groups=groups)
    base_res["hyperparameters"] = {"C": base_info["best_C"]}
    base_res["latency_ms_per_message"] = 1000 * (time.perf_counter() - t1) / max(1, len(x_te))

    # ---- DistilBERT --------------------------------------------------------
    clf = ScamClassifier.load(task)
    t1 = time.perf_counter()
    bert_test = clf.logits(x_te)
    bert_ms = 1000 * (time.perf_counter() - t1) / max(1, len(x_te))
    bert_val = clf.logits(x_va)
    bert_res = score_model("DistilBERT", bert_val, y_va, bert_test, y_te, groups=groups)
    bert_res["latency_ms_per_message"] = bert_ms
    bert_res["device"] = str(clf.device)
    bert_res["trained_temperature_matches"] = bool(abs(bert_res["temperature"] - clf.temperature) < 1e-3)

    result = {"task": task, "labels": labels, "models": [base_res, bert_res]}

    # ---- extra detail ------------------------------------------------------
    bert_pred, base_pred = bert_test.argmax(1), base_test.argmax(1)
    if task == "binary":
        for res, pred in ((base_res, base_pred), (bert_res, bert_pred)):
            p, r, f, _ = precision_recall_fscore_support(y_te, pred, labels=[1], zero_division=0)
            res["spam_class"] = {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f[0])}
    else:
        df = pd.read_csv(PROCESSED / "type_test.csv")
        result["per_class"] = {"DistilBERT": per_class(y_te, bert_pred, labels), "baseline": per_class(y_te, base_pred, labels)}
        result["confusion_matrix_distilbert"] = confusion_matrix(y_te, bert_pred, labels=range(len(labels))).tolist()
        # False-positive behaviour on the two kinds of legitimate message.
        legit = labels.index("legitimate")
        fp = {}
        for source, group in df.groupby("source"):
            if group["label"].iloc[0] != "legitimate":
                continue
            idx = group.index.to_numpy()
            fp[source] = {
                "n": int(len(idx)),
                "baseline_false_positive_rate": float((base_pred[idx] != legit).mean()),
                "distilbert_false_positive_rate": float((bert_pred[idx] != legit).mean()),
            }
        result["legitimate_false_positive_rates"] = fp
        # Accuracy per held-out template (are some skeletons much harder?).
        df = df.assign(bert_ok=(bert_pred == y_te), base_ok=(base_pred == y_te))
        hard = (
            df[df["source"] != "uci_ham"].groupby("template_id")[["bert_ok", "base_ok"]].mean().round(3)
            .sort_values("bert_ok").head(5)
        )
        result["hardest_test_templates"] = hard.reset_index().to_dict(orient="records")
        result["test_templates"] = int(df["template_id"].nunique())
    return result


def transfer_check() -> dict:
    """How does the binary (UCI) model do on payment-scam messages?

    UCI spam is general spam, so a gap here is expected and is reported in the
    README's limitations. Positive class = any of the five scam types."""
    df = pd.read_csv(PROCESSED / "type_test.csv")
    texts = df["text"].astype(str).tolist()
    y_true = (df["label"] != "legitimate").astype(int).to_numpy()

    x_tr, y_tr = load_split("binary", "train")
    x_va, y_va = load_split("binary", "val")
    base, _ = train_baseline(x_tr, y_tr, x_va, y_va)
    clf = ScamClassifier.load("binary")
    out = {"n": len(df), "scam_share": float(y_true.mean())}
    for name, pred in (
        ("baseline", decision_logits(base, texts).argmax(1)),
        ("distilbert", clf.logits(texts).argmax(1)),
    ):
        scam, bank = y_true == 1, (df["source"] == "synthetic_bank").to_numpy()
        out[name] = {
            "recall_on_payment_scams": float(pred[scam].mean()),
            "false_positive_rate_on_bank_messages": float(pred[bank].mean()),
            "false_positive_rate_on_uci_ham": float(pred[(df["source"] == "uci_ham").to_numpy()].mean()),
        }
    return out


# --------------------------------------------------------------------------- #

def _fmt(x: float) -> str:
    return f"{x:.3f}"


def to_markdown(results: dict) -> str:
    lines = ["# Classifier results (test sets)", ""]
    for task, title in (("binary", "Step 1: spam vs legitimate (UCI SMS Spam Collection)"),
                        ("type", "Step 2: scam type, 6 classes (synthetic scams, template-held-out split)")):
        r = results[task]
        lines += [f"## {title}", "", "| Model | Macro F1 (95% CI) | Macro precision | Macro recall | ECE before scaling | ECE after scaling | Latency ms/msg |",
                  "|---|---|---|---|---|---|---|"]
        for m in r["models"]:
            lo, hi = m["macro_f1_ci95"]
            lines.append(
                f"| {m['model']} | {_fmt(m['macro_f1'])} ({_fmt(lo)} to {_fmt(hi)}) | {_fmt(m['macro_precision'])} | "
                f"{_fmt(m['macro_recall'])} | {_fmt(m['ece_uncalibrated'])} | {_fmt(m['ece_calibrated'])} | "
                f"{m['latency_ms_per_message']:.2f} |"
            )
        lines.append("")
        if task == "type":
            lines.append(f"n_test = {r['models'][0]['n_test']} messages from {r['test_templates']} templates "
                         "(CI resamples templates, not messages, because messages from one template are near-identical).")
        else:
            lines.append(f"n_test = {r['models'][0]['n_test']} (CI resamples messages).")
        if task == "binary":
            lines += ["", "Spam-class precision / recall:", "", "| Model | Precision | Recall |", "|---|---|---|"]
            for m in r["models"]:
                lines.append(f"| {m['model']} | {_fmt(m['spam_class']['precision'])} | {_fmt(m['spam_class']['recall'])} |")
        else:
            lines += ["", "False-positive rate on legitimate messages (lower is better):", "",
                      "| Legitimate source | n | Baseline | DistilBERT |", "|---|---|---|---|"]
            for src, v in r["legitimate_false_positive_rates"].items():
                lines.append(f"| {src} | {v['n']} | {_fmt(v['baseline_false_positive_rate'])} | {_fmt(v['distilbert_false_positive_rate'])} |")
            lines += ["", "DistilBERT per class:", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
            for k, v in r["per_class"]["DistilBERT"].items():
                lines.append(f"| {k} | {_fmt(v['precision'])} | {_fmt(v['recall'])} | {_fmt(v['f1'])} | {v['support']} |")
        lines.append("")
    t = results["transfer_check"]
    lines += ["## Transfer check: binary UCI models applied to payment-scam messages", "",
              f"Test messages: {t['n']} ({t['scam_share']:.0%} payment scams). Positive = predicted spam.", "",
              "| Model | Recall on payment scams | FPR on synthetic bank messages | FPR on UCI ham |", "|---|---|---|---|"]
    for name in ("baseline", "distilbert"):
        v = t[name]
        lines.append(f"| {name} | {_fmt(v['recall_on_payment_scams'])} | {_fmt(v['false_positive_rate_on_bank_messages'])} | {_fmt(v['false_positive_rate_on_uci_ham'])} |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    results = {"binary": run_task("binary"), "type": run_task("type")}
    results["transfer_check"] = transfer_check()
    (RESULTS / "classifier_results.json").write_text(json.dumps(results, indent=2))
    md = to_markdown(results)
    (RESULTS / "classifier_results.md").write_text(md, encoding="utf-8")
    print(md)
