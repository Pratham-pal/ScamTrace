"""GraphRAG context: graph evidence + guidance passages, each with a source ID.

    ctx = build_context(message, index, graph)
    ctx.evidence          # list in the README output format
    ctx.render()          # text block for an LLM prompt; every line starts with [G1] / [R1]

The LLM (Stage 3) must cite those IDs, and a claim without a retrieved source is not
allowed. Nothing here calls an LLM.

Decision (checked, see README): the raw message is used as the search query. Removing
phone numbers / UPI IDs / links from it did not improve retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.entities.extract import Entities, extract_entities
from src.graph.store import DEFAULT_LINK_TYPES, GraphStore, find_linked_cases, graph_evidence
from src.retrieval.search import GuidanceIndex

MAX_PASSAGE_CHARS = 900


@dataclass
class InvestigationContext:
    message: str
    entities: Entities
    graph_items: list[dict] = field(default_factory=list)      # each has an "id" like G1
    guidance_items: list[dict] = field(default_factory=list)   # each has an "id" like R1
    linked_cases: list[dict] = field(default_factory=list)
    guidance_top_score: float | None = None                    # top-1 embedding cosine (evidence strength)

    @property
    def evidence(self) -> list[dict]:
        """README output format: {"source", "detail"[, "citation"]}."""
        out = [{"source": "graph", "detail": g["detail"], "cases": g["cases"]} for g in self.graph_items]
        out += [{"source": "guidance", "detail": r["excerpt"], "citation": r["citation"]} for r in self.guidance_items]
        return out

    @property
    def source_ids(self) -> set[str]:
        return {i["id"] for i in self.graph_items + self.guidance_items}

    def render(self) -> str:
        lines = []
        for g in self.graph_items:
            cases = ", ".join(g["cases"][:5]) + (", ..." if len(g["cases"]) > 5 else "")
            lines.append(f"[{g['id']}] Graph: {g['detail']} ({cases}).")
        for r in self.guidance_items:
            lines.append(f"[{r['id']}] {r['citation']} (retrieved {r['accessed']}): {r['excerpt']}")
        return "\n".join(lines) if lines else "(no evidence retrieved)"


def _excerpt(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_PASSAGE_CHARS else text[: MAX_PASSAGE_CHARS - 3].rstrip() + "..."


def graph_items_for(graph: GraphStore, entities: Entities, link_types: tuple[str, ...] = DEFAULT_LINK_TYPES) -> list[dict]:
    """Graph evidence items with IDs G1, G2, ..."""
    return [{"id": f"G{n}", **item} for n, item in enumerate(graph_evidence(graph, entities, link_types), start=1)]


def linked_cases_for(graph: GraphStore, entities: Entities, link_types: tuple[str, ...] = DEFAULT_LINK_TYPES) -> list[dict]:
    return [
        {"case_id": l.case_id, "scam_type": l.scam_type, "shared": l.shared, "hop": l.hop}
        for l in find_linked_cases(graph, entities, link_types)
    ]


def guidance_items_for(index: GuidanceIndex, query: str, k: int = 3, method: str = "hybrid") -> tuple[list[dict], float | None]:
    """Guidance passages with IDs R1, R2, ... and the top-1 embedding cosine for `query`."""
    items = []
    for n, hit in enumerate(index.search(query, k=k, method=method), start=1):
        c = hit.chunk
        items.append({
            "id": f"R{n}", "chunk_id": c["id"], "citation": c["citation"], "url": c["url"],
            "accessed": c["accessed"], "excerpt": _excerpt(c["text"]), "rrf_score": hit.score,
        })
    dense = index.search_dense(query, k=1)
    return items, (dense[0].score if dense else None)


def build_context(
    message: str,
    index: GuidanceIndex | None,
    graph: GraphStore | None,
    k: int = 3,
    link_types: tuple[str, ...] = DEFAULT_LINK_TYPES,
    entities: Entities | None = None,
) -> InvestigationContext:
    entities = entities or extract_entities(message)
    ctx = InvestigationContext(message=message, entities=entities)
    if graph is not None:
        ctx.graph_items = graph_items_for(graph, entities, link_types)
        ctx.linked_cases = linked_cases_for(graph, entities, link_types)
    if index is not None:
        ctx.guidance_items, ctx.guidance_top_score = guidance_items_for(index, message, k)
    return ctx
