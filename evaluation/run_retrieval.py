"""Evaluate guidance retrieval: BM25 vs embeddings vs hybrid (RRF).

    python -m src.retrieval.index            # once
    python -m evaluation.run_retrieval

Metrics (per query, then averaged; 95% CI = bootstrap over queries):
    Recall@5   fraction of the query's gold chunks found in the top 5
    Hit@5      1 if at least one gold chunk is in the top 5
    MRR        1 / rank of the first gold chunk within the top 20 (0 if absent)

Out-of-corpus queries have no gold chunk. They are used for a separate check:
can the top retrieval score tell "guidance exists" from "guidance does not exist"?
(AUROC of the top-1 score; this decides whether Stage 3 can use scores as an
evidence-sufficiency signal.)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.retrieval.search import GuidanceIndex

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ROOT / "data" / "eval_retrieval.json"
RESULTS = ROOT / "results"
METHODS = ("bm25", "dense", "hybrid")
K, DEPTH = 5, 20


def bootstrap_mean_ci(values, n=2000, seed=0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def per_query_scores(index: GuidanceIndex, queries: list[dict], method: str) -> dict:
    recall, hit, rr, latencies = [], [], [], []
    for q in queries:
        t0 = time.perf_counter()
        hits = index.search(q["query"], k=DEPTH, method=method)
        latencies.append((time.perf_counter() - t0) * 1000)
        ids = [h.id for h in hits]
        gold = set(q["gold"])
        top = set(ids[:K])
        recall.append(len(gold & top) / len(gold))
        hit.append(1.0 if gold & top else 0.0)
        rank = next((i for i, x in enumerate(ids, 1) if x in gold), None)
        rr.append(1.0 / rank if rank else 0.0)
    return {"recall": recall, "hit": hit, "rr": rr, "latency_ms": float(np.mean(latencies))}


def summarise(s: dict) -> dict:
    out = {"latency_ms": s["latency_ms"], "n": len(s["recall"])}
    for name, key in (("recall_at_5", "recall"), ("hit_at_5", "hit"), ("mrr", "rr")):
        out[name] = float(np.mean(s[key]))
        out[name + "_ci95"] = bootstrap_mean_ci(s[key])
    return out


def main() -> dict:
    data = json.loads(QUERIES.read_text(encoding="utf-8"))["queries"]
    in_corpus = [q for q in data if q["gold"]]
    out_corpus = [q for q in data if not q["gold"]]
    index = GuidanceIndex.load()
    index.search("warm up", k=1, method="hybrid")  # load the embedding model before timing

    result: dict = {"n_in_corpus": len(in_corpus), "n_out_of_corpus": len(out_corpus), "overall": {}, "by_type": {}}
    for method in METHODS:
        result["overall"][method] = summarise(per_query_scores(index, in_corpus, method))
    for qtype in sorted({q["type"] for q in in_corpus}):
        subset = [q for q in in_corpus if q["type"] == qtype]
        result["by_type"][qtype] = {m: summarise(per_query_scores(index, subset, m)) for m in METHODS}
        result["by_type"][qtype]["n"] = len(subset)

    # Evidence-sufficiency check: can the top-1 score separate in-corpus from out-of-corpus queries?
    labels = [1] * len(in_corpus) + [0] * len(out_corpus)
    queries_all = in_corpus + out_corpus
    top_dense = [index.search_dense(q["query"], 1)[0].score for q in queries_all]
    top_bm25 = [(h[0].score if (h := index.search_bm25(q["query"], 1)) else 0.0) for q in queries_all]   # no matching word -> 0
    adjacent = [i for i, q in enumerate(out_corpus) if q.get("scam_adjacent")]
    keep = list(range(len(in_corpus))) + [len(in_corpus) + i for i in adjacent]
    adj_labels = [labels[i] for i in keep]
    result["abstention_check"] = {
        "scam_adjacent_n": len(adjacent),
        "dense_top1_cosine_auroc_scam_adjacent_only": float(roc_auc_score(adj_labels, [top_dense[i] for i in keep])),
        "bm25_top1_score_auroc_scam_adjacent_only": float(roc_auc_score(adj_labels, [top_bm25[i] for i in keep])),
        "dense_top1_max_out_of_corpus": float(max(top_dense[len(in_corpus):])),
        "dense_top1_min_in_corpus": float(min(top_dense[: len(in_corpus)])),
        "dense_top1_cosine_auroc": float(roc_auc_score(labels, top_dense)),
        "bm25_top1_score_auroc": float(roc_auc_score(labels, top_bm25)),
        "dense_top1_mean_in_corpus": float(np.mean(top_dense[: len(in_corpus)])),
        "dense_top1_mean_out_of_corpus": float(np.mean(top_dense[len(in_corpus):])),
        "note": "AUROC 0.5 = scores carry no signal; 1.0 = perfect separation.",
    }
    # Failures worth reading.
    misses = []
    for q in in_corpus:
        ids = [h.id for h in index.search(q["query"], K, "hybrid")]
        if not set(q["gold"]) & set(ids):
            misses.append({"id": q["id"], "type": q["type"], "query": q["query"], "gold": q["gold"], "top5": ids})
    result["hybrid_misses_at_5"] = misses
    return result


def to_markdown(r: dict) -> str:
    f = lambda x: f"{x:.3f}"
    ci = lambda m, key: f"{f(m[key])} ({f(m[key + '_ci95'][0])} to {f(m[key + '_ci95'][1])})"
    lines = ["# Retrieval results", "",
             f"{r['n_in_corpus']} in-corpus queries (gold chunks hand-labelled) and {r['n_out_of_corpus']} out-of-corpus queries. "
             "Corpus: RBI BE(A)WARE booklet + press release, 82 chunks. 95% CI: bootstrap over queries.", "",
             "## Overall", "", "| Method | Recall@5 | Hit@5 | MRR | ms/query |", "|---|---|---|---|---|"]
    for m in METHODS:
        o = r["overall"][m]
        lines.append(f"| {m} | {ci(o, 'recall_at_5')} | {ci(o, 'hit_at_5')} | {ci(o, 'mrr')} | {o['latency_ms']:.1f} |")
    lines += ["", "## By query type", "", "| Query type | n | Method | Recall@5 | Hit@5 | MRR |", "|---|---|---|---|---|---|"]
    for t, d in r["by_type"].items():
        for m in METHODS:
            lines.append(f"| {t} | {d['n']} | {m} | {f(d[m]['recall_at_5'])} | {f(d[m]['hit_at_5'])} | {f(d[m]['mrr'])} |")
    a = r["abstention_check"]
    lines += ["", "## Can the top score tell whether guidance exists?", "",
              f"- AUROC of top-1 embedding cosine: **{f(a['dense_top1_cosine_auroc'])}** "
              f"(mean {f(a['dense_top1_mean_in_corpus'])} in-corpus vs {f(a['dense_top1_mean_out_of_corpus'])} out-of-corpus)",
              f"- AUROC of top-1 BM25 score: **{f(a['bm25_top1_score_auroc'])}**",
              f"- Only the {a['scam_adjacent_n']} scam-adjacent out-of-corpus queries (refund, electricity, customs, challan): "
              f"embedding AUROC **{f(a['dense_top1_cosine_auroc_scam_adjacent_only'])}**, BM25 AUROC **{f(a['bm25_top1_score_auroc_scam_adjacent_only'])}**",
              f"- Highest out-of-corpus top-1 cosine {f(a['dense_top1_max_out_of_corpus'])} vs lowest in-corpus {f(a['dense_top1_min_in_corpus'])}", ""]
    lines += ["## Hybrid misses at 5", ""]
    for m in r["hybrid_misses_at_5"]:
        lines.append(f"- `{m['id']}` ({m['type']}): {m['query']}  \n  gold: {', '.join(g.split('/', 1)[1] for g in m['gold'])}; "
                     f"got: {', '.join(x.split('/', 1)[1] for x in m['top5'])}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    res = main()
    (RESULTS / "retrieval_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = to_markdown(res)
    (RESULTS / "retrieval_results.md").write_text(md, encoding="utf-8")
    print(md)
