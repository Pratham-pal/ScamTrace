"""Load the synthetic cases into a graph.

    python -m src.graph.load                    # in-memory: build, print statistics
    python -m src.graph.load --backend neo4j    # needs: docker compose up -d, and .env

Entities are extracted from each case's message text with the Stage 1 extractor, so
the graph holds normalised values only (no message text is stored in the graph).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.graph.store import CaseRecord, GraphStore, InMemoryGraph, Neo4jGraph

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "data" / "synthetic_cases.json"


def load_case_records(path: Path = CASES) -> list[CaseRecord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [CaseRecord.from_text(c["id"], c["text"], c["scam_type"]) for c in data["cases"]]


def make_store(backend: str = "memory") -> GraphStore:
    if backend == "memory":
        return InMemoryGraph()
    if backend == "neo4j":
        try:
            from dotenv import load_dotenv  # optional
            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
        password = os.environ.get("NEO4J_PASSWORD", "")
        if not password:
            raise SystemExit("NEO4J_PASSWORD is not set (copy .env.example to .env and fill it in).")
        store = Neo4jGraph(os.environ.get("NEO4J_URI", "bolt://localhost:7687"), os.environ.get("NEO4J_USER", "neo4j"), password)
        store.create_constraints()
        return store
    raise ValueError(f"unknown backend {backend!r}")


def build_graph(backend: str = "memory", path: Path = CASES) -> GraphStore:
    store = make_store(backend)
    store.add_cases(load_case_records(path))
    return store


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["memory", "neo4j"], default="memory")
    args = ap.parse_args()
    graph = build_graph(args.backend)
    print(f"{args.backend} graph loaded:", json.dumps(graph.stats()))
