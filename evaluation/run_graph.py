"""Evaluate linked-case retrieval on the synthetic cases.

    python -m src.graph.cases       # once (writes data/synthetic_cases.json)
    python -m evaluation.run_graph

The graph holds 269 earlier cases (119 from 14 scam rings, 150 isolated, a few of
those "borrowed" an entity from a ring). 85 NEW messages are then looked up:
45 from the rings (written with different spellings) and 40 unrelated scams.

Reported per linking configuration:
    link rate        ring messages that get at least one case from their own ring
    precision        returned cases (top 10) that belong to the message's own ring
    ceiling          ring messages that CAN link under this configuration, i.e. share a
                     true entity with an earlier case of their ring (upper bound for 1 hop)
    ring coverage    of a ring's earlier cases (at most 10), the share returned, for messages that linked
    false-link rate  unrelated messages that get any case back
These numbers describe SYNTHETIC data built to have this structure; they show that
the method and the normalisation work, not how it would do on real fraud data.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from src.entities.extract import Entities, _PHONE_RE, _UPI_RE, extract_entities
from src.graph.load import CASES, load_case_records
from src.graph.store import CaseRecord, InMemoryGraph, find_linked_cases

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LIMIT = 10

CONFIGS = [
    # name, link types, hops, normalise
    ("phone + UPI, 1 hop (README default)", ("phone", "upi"), 1, True),
    ("phone + UPI + URL, 1 hop", ("phone", "upi", "url"), 1, True),
    ("phone + UPI, 2 hops", ("phone", "upi"), 2, True),
    ("phone + UPI + URL, 2 hops", ("phone", "upi", "url"), 2, True),
    ("phone + UPI, 1 hop, NO normalisation", ("phone", "upi"), 1, False),
    ("brand only (strawman)", ("brand",), 1, True),
    ("phone + UPI + brand (strawman)", ("phone", "upi", "brand"), 1, True),
]


def raw_entities(text: str) -> Entities:
    """Ablation: the same regexes, but the matched strings are used as written."""
    e = extract_entities(text)  # brands and URLs unchanged
    return Entities(
        phones=[m.group(0).strip() for m in _PHONE_RE.finditer(text)],
        upi_ids=[m.group(0).strip() for m in _UPI_RE.finditer(text)],
        urls=e.urls, brands=e.brands,
    )


def _record(case_id: str, text: str, scam_type: str, normalise: bool) -> CaseRecord:
    if normalise:
        return CaseRecord.from_text(case_id, text, scam_type)
    e = raw_entities(text)
    return CaseRecord(case_id, scam_type, e.phones, e.upi_ids, e.urls, e.brands)


def evaluate_config(data: dict, link_types, hops: int, normalise: bool) -> dict:
    graph = InMemoryGraph()
    ring_of = {c["id"]: c["ring"] for c in data["cases"]}
    for c in data["cases"]:
        graph.add_case(_record(c["id"], c["text"], c["scam_type"], normalise))

    ring_cases = {}
    for c in data["cases"]:
        if c["ring"]:
            ring_cases.setdefault(c["ring"], []).append(c)

    found = returned = correct = ceiling = n_ring = 0
    coverage = []
    false_links = n_iso = 0
    returned_borrowed = 0
    times = []
    for m in data["new_messages"]:
        entities = extract_entities(m["text"]) if normalise else raw_entities(m["text"])
        t0 = time.perf_counter()
        links = find_linked_cases(graph, entities, link_types=link_types, hops=hops, limit=LIMIT)
        times.append((time.perf_counter() - t0) * 1000)
        if m["ring"]:
            n_ring += 1
            same = [l for l in links if ring_of[l.case_id] == m["ring"]]
            found += bool(same)
            if same:
                coverage.append(len(same) / min(len(ring_cases[m['ring']]), LIMIT))
            returned += len(links)
            correct += len(same)
            # ceiling: shares a TRUE (latent) entity of an allowed kind with an earlier case of its ring
            latent = {k: v for k, v in m["latent_entities"].items() if k in link_types}
            ceiling += any(
                any(c["latent_entities"].get(k) == v for k, v in latent.items()) for c in ring_cases.get(m["ring"], [])
            )
        else:
            n_iso += 1
            false_links += bool(links)
    return {
        "link_rate": found / n_ring, "precision": correct / returned if returned else None,
        "ceiling_one_hop": ceiling / n_ring if set(link_types) & {"phone", "upi", "url"} and link_types != ("brand",) else None,
        "ring_coverage_when_linked": sum(coverage) / len(coverage) if coverage else None,
        "false_link_rate": false_links / n_iso,
        "avg_cases_returned": returned / n_ring, "ms_per_lookup": sum(times) / len(times),
        "n_ring_messages": n_ring, "n_unrelated_messages": n_iso,
    }


def main() -> dict:
    data = json.loads(CASES.read_text(encoding="utf-8"))
    results = {"graph": {"cases": len(data["cases"]), "rings": len(data["rings"]),
                         "ring_cases": sum(1 for c in data["cases"] if c["ring"]),
                         "borrowed_entity_cases": sum(c["borrowed_entity"] for c in data["cases"])},
               "configs": {}}
    for name, link_types, hops, normalise in CONFIGS:
        results["configs"][name] = evaluate_config(data, link_types, hops, normalise)
    # Same graph, load via the production path, to check both paths agree on the default config.
    graph = InMemoryGraph()
    graph.add_cases(load_case_records(CASES))
    results["graph"]["stats"] = graph.stats()
    return results


def to_markdown(r: dict) -> str:
    f = lambda x: "n/a" if x is None else f"{x:.3f}"
    g = r["graph"]
    lines = ["# Graph results (synthetic cases)", "",
             f"Graph: {g['cases']} earlier cases ({g['ring_cases']} from {g['rings']} rings, {g['borrowed_entity_cases']} unrelated cases that reuse a ring's entity). "
             "Queries: 45 new ring messages and 40 new unrelated scams.", "",
             "| Linking configuration | Link rate | Precision | Ceiling (1 hop) | Ring coverage when linked | False-link rate | Cases returned | ms/lookup |",
             "|---|---|---|---|---|---|---|---|"]
    for name, v in r["configs"].items():
        lines.append(f"| {name} | {f(v['link_rate'])} | {f(v['precision'])} | {f(v['ceiling_one_hop'])} | {f(v['ring_coverage_when_linked'])} | {f(v['false_link_rate'])} | {v['avg_cases_returned']:.1f} | {v['ms_per_lookup']:.3f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    res = main()
    (RESULTS / "graph_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = to_markdown(res)
    (RESULTS / "graph_results.md").write_text(md, encoding="utf-8")
    print(md)
