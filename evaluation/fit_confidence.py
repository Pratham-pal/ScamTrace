"""Fit the learned confidence model on a DEVELOPMENT set (never the 100 test cases).

    python -m evaluation.fit_confidence [--decoy-rate 0.2]

Development set (written to data/dev_cases.json so the fit can be reproduced):
  * scam-type validation split (Stage 1): all genuine messages and an equal number of scam messages
  * the 85 "new" messages from the synthetic graph set (45 ring members, 40 unrelated scams)
  * DECOYS: a share of the genuine messages get a phone number, UPI ID or link that also appears in a
    scam case appended ("For queries call ..."), so the model can learn that a graph link is not always proof.
    The decoy rate is an ASSUMPTION about real traffic, not a measurement. Without decoys every linked
    message is a scam by construction and the learned graph weight would be meaninglessly large.

Learns: logistic regression on [classifier logit, log(1+linked cases), guidance cosine] -> P(scam).
Chooses (on the development set only, then frozen):
  t_hi          lowest confidence at which accepted answers are >= 95% correct (needs >= 30 accepted)
  t_lo          midpoint of 0.5 and t_hi (a convention, not tuned)
  tau_guidance  cut-off on the top embedding cosine between "guidance exists" and "does not", from the
                62 retrieval queries (midpoint of the gap between the two groups)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.agent.confidence import FEATURES, ConfidenceModel, features
from src.agent.factory import Resources
from src.entities.extract import extract_entities
from src.graph.store import find_linked_cases

ROOT = Path(__file__).resolve().parents[1]
DEV_PATH = ROOT / "data" / "dev_cases.json"
OUT_JSON = ROOT / "results" / "confidence_fit.json"
OUT_MD = ROOT / "results" / "confidence_fit.md"
TARGET_ACC, MIN_ACCEPTED = 0.95, 30
LINK_TYPES = ("phone", "upi", "url")


def build_dev(decoy_rate: float, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    val = pd.read_csv(ROOT / "data" / "processed" / "type_val.csv")
    legit = val[val.label == "legitimate"]
    scam = val[val.label != "legitimate"].sample(n=len(legit), random_state=seed)
    syn = json.loads((ROOT / "data" / "synthetic_cases.json").read_text(encoding="utf-8"))
    # entities that really occur in graph cases (ring entities that never appear in a case cannot collide)
    from src.graph.load import build_graph
    g = build_graph()
    pool = []
    for r in syn["rings"]:
        for kind, vals in r["entities"].items():
            pool += [(kind, v) for v in vals if g.cases_mentioning({kind: [v]})]
    cases = []
    for i, row in enumerate(legit.itertuples()):
        text, decoy = row.text, False
        if rng.random() < decoy_rate:
            kind, val_ = pool[int(rng.integers(0, len(pool)))]
            tail = {"phone": f" For queries call {val_}.", "upi": f" Pay at {val_}.", "url": f" Details: https://{val_}"}[kind]
            text, decoy = text + tail, True
        cases.append({"id": f"DEV-L{i:03d}", "text": text, "is_scam": 0, "kind": "legit_decoy" if decoy else "legit"})
    for i, row in enumerate(scam.itertuples()):
        cases.append({"id": f"DEV-S{i:03d}", "text": row.text, "is_scam": 1, "kind": "scam"})
    # neutral-sounding messages: the text alone says little, the entity is the signal (wording differs from the
    # test cases in data/eval_cases.json). Ring entity -> scam; a share `decoy_rate` of linked ones are genuine.
    neutral = [
        "Hello, please call {phone} to continue with your request.",
        "Kindly pay Rs {amt} to {upi} to proceed. Thank you.",
        "Your request is noted. Reach us on {phone}.",
        "Hi! Confirm your details at https://{url} when free.",
        "Thanks for your interest. Send the fee to {upi} and share the screenshot.",
        "Your application is under process. Contact {phone} for the next step.",
        "Please WhatsApp {phone} with your details.",
        "For the pending request, approve the Rs {amt} request from {upi}.",
    ]
    by_kind = {k: [v for kk, v in pool if kk == k] for k in ("phone", "upi", "url")}

    def fill(tpl: str, source: dict) -> str:
        pick = lambda k: source[k][int(rng.integers(0, len(source[k])))]
        return tpl.format(phone=pick("phone"), upi=pick("upi"), url=pick("url"), amt=int(rng.integers(2, 40)) * 50)

    fresh = {"phone": [f"90000{int(rng.integers(10000, 99999))}" for _ in range(30)],
             "upi": [f"shop{int(rng.integers(100, 999))}@examplebank" for _ in range(30)],
             "url": [f"fresh-site{int(rng.integers(100, 999))}.in" for _ in range(30)]}
    n_scam_neutral = 40
    n_decoy_neutral = int(round(n_scam_neutral * decoy_rate / max(1e-9, 1 - decoy_rate)))
    for i in range(n_scam_neutral):
        cases.append({"id": f"DEV-NS{i:03d}", "text": fill(neutral[i % len(neutral)], by_kind), "is_scam": 1, "kind": "neutral_ring_scam"})
    for i in range(n_decoy_neutral):
        cases.append({"id": f"DEV-ND{i:03d}", "text": fill(neutral[i % len(neutral)], by_kind), "is_scam": 0, "kind": "neutral_decoy_legit"})
    for i in range(20):
        cases.append({"id": f"DEV-NC{i:03d}", "text": fill(neutral[i % len(neutral)], fresh), "is_scam": 0, "kind": "neutral_clean_legit"})
    for m in syn["new_messages"]:
        cases.append({"id": f"DEV-{m['id']}", "text": m["text"], "is_scam": 1, "kind": "scam_ring" if m.get("ring") else "scam_new"})
    return cases


def tau_from_retrieval(index) -> dict:
    qs = json.loads((ROOT / "data" / "eval_retrieval.json").read_text(encoding="utf-8"))["queries"]
    inc, ooc = [], []
    for q in qs:
        top = index.search_dense(q["query"], k=1)[0].score
        (ooc if q["type"] == "out_of_corpus" else inc).append(top)
    lo, hi = max(ooc), min(inc)
    return {"tau": float((lo + hi) / 2), "max_out_of_corpus": float(lo), "min_in_corpus": float(hi),
            "separable": bool(lo < hi), "n_in": len(inc), "n_out": len(ooc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoy-rate", type=float, default=0.2)
    args = ap.parse_args()

    res = Resources(need_confidence=False)
    cases = build_dev(args.decoy_rate)
    DEV_PATH.write_text(json.dumps({"decoy_rate": args.decoy_rate, "cases": cases}, indent=1, ensure_ascii=False), encoding="utf-8")

    X, y = [], []
    for c in cases:
        p_scam = 1.0 - res.classifier.classify(c["text"])["probabilities"]["legitimate"]
        n_linked = len(find_linked_cases(res.graph, extract_entities(c["text"]), LINK_TYPES))
        top = res.index.search_dense(c["text"], k=1)[0].score
        X.append(features(p_scam, n_linked, top))
        c.update(p_scam_clf=p_scam, n_linked=n_linked, guidance_top=top)
        y.append(c["is_scam"])
    X, y = np.array(X), np.array(y)

    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X, y)
    p = lr.predict_proba(X)[:, 1]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    p_cv = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000), X, y, cv=cv, method="predict_proba")[:, 1]
    p_clf_only = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000), X[:, :1], y, cv=cv, method="predict_proba")[:, 1]
    raw_clf = np.array([c["p_scam_clf"] for c in cases])

    def acc(pp):
        return float(((pp >= 0.5) == y).mean())

    def logloss(pp):
        pp = np.clip(pp, 1e-6, 1 - 1e-6)
        return float(-(y * np.log(pp) + (1 - y) * np.log(1 - pp)).mean())

    # thresholds from the cross-validated scores (out-of-fold), not the in-sample fit
    conf = np.maximum(p_cv, 1 - p_cv)
    correct = ((p_cv >= 0.5) == y)
    t_hi = None
    for t in np.unique(np.round(conf, 3)):
        m = conf >= t
        if m.sum() >= MIN_ACCEPTED and correct[m].mean() >= TARGET_ACC:
            t_hi = float(t)
            break
    if t_hi is None:
        t_hi = float(np.quantile(conf, 0.8))
    t_lo = 0.5 + (t_hi - 0.5) / 2
    m = conf >= t_hi
    tau = tau_from_retrieval(res.index)

    model = ConfidenceModel(coef=[float(w) for w in lr.coef_[0]], intercept=float(lr.intercept_[0]), t_hi=t_hi, t_lo=t_lo,
                            tau_guidance=tau["tau"], link_types=LINK_TYPES,
                            meta={"n_dev": len(cases), "decoy_rate": args.decoy_rate, "features": FEATURES})
    model.save()

    kinds = pd.Series([c["kind"] for c in cases]).value_counts().to_dict()
    report = {
        "n_dev": len(cases), "kinds": kinds, "decoy_rate": args.decoy_rate,
        "coef": dict(zip(FEATURES, model.coef)), "intercept": model.intercept,
        "accuracy_cv": acc(p_cv), "accuracy_classifier_only_cv": acc(p_clf_only),
        "accuracy_raw_classifier": float(((raw_clf >= 0.5) == y).mean()),
        "logloss_cv": logloss(p_cv), "logloss_classifier_only_cv": logloss(p_clf_only),
        "t_hi": t_hi, "t_lo": t_lo, "accepted_share_cv": float(m.mean()), "accepted_accuracy_cv": float(correct[m].mean()),
        "escalate_share_cv": float((conf < t_lo).mean()), "retry_share_cv": float(((conf >= t_lo) & (conf < t_hi)).mean()),
        "tau_guidance": tau,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    OUT_MD.write_text(
        "# Confidence model fit (development set, 5-fold cross-validated)\n\n"
        f"Development cases: {len(cases)} {kinds}; decoy rate {args.decoy_rate} (assumption).\n\n"
        "| Feature | Weight |\n|---|---|\n" + "\n".join(f"| {k} | {v:.3f} |" for k, v in report["coef"].items()) + f"\n| intercept | {model.intercept:.3f} |\n\n"
        "| | Accuracy (CV) | Log-loss (CV) |\n|---|---|---|\n"
        f"| Raw classifier (P(scam) >= 0.5) | {report['accuracy_raw_classifier']:.3f} | |\n"
        f"| Logistic regression, classifier logit only | {report['accuracy_classifier_only_cv']:.3f} | {report['logloss_classifier_only_cv']:.3f} |\n"
        f"| Logistic regression, all three features | {report['accuracy_cv']:.3f} | {report['logloss_cv']:.3f} |\n\n"
        f"Thresholds: t_hi = {t_hi:.3f}, t_lo = {t_lo:.3f}. Out-of-fold: {report['accepted_share_cv']:.1%} of cases accepted at "
        f"{report['accepted_accuracy_cv']:.1%} accuracy, {report['retry_share_cv']:.1%} retry band, {report['escalate_share_cv']:.1%} escalated.\n\n"
        f"Guidance cut-off tau = {tau['tau']:.3f} (largest out-of-corpus cosine {tau['max_out_of_corpus']:.3f}, smallest in-corpus {tau['min_in_corpus']:.3f}, separable: {tau['separable']}).\n",
        encoding="utf-8")
    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
