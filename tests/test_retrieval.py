import json
from pathlib import Path

import numpy as np
import pytest

from src.graph.store import CaseRecord, InMemoryGraph
from src.retrieval.context import build_context
from src.retrieval.ingest import parse_manual_markdown
from src.retrieval.search import GuidanceIndex, tokenize

ROOT = Path(__file__).resolve().parents[1]

CHUNKS = [
    {"id": "d/a", "citation": "Doc, A", "url": "u", "accessed": "2026-12-25", "text": "Never share your UPI PIN to receive money.",
     "retrieval_text": "Online sales. Never share your UPI PIN to receive money."},
    {"id": "d/b", "citation": "Doc, B", "url": "u", "accessed": "2026-12-25", "text": "Avoid public charging ports because of malware.",
     "retrieval_text": "Juice jacking. Avoid public charging ports because of malware."},
    {"id": "d/c", "citation": "Doc, C", "url": "u", "accessed": "2026-12-25", "text": "Loan processing fee is never demanded upfront.",
     "retrieval_text": "Loans. Loan processing fee is never demanded upfront."},
]


class _StubIndex(GuidanceIndex):
    """Deterministic hashed bag-of-words embeddings instead of the real model."""

    def _encode(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, hash(tok) % 64] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


@pytest.fixture()
def index():
    return _StubIndex.build(CHUNKS, "stub")


def test_tokenize_lowercases_stems_and_drops_stopwords():
    assert tokenize("The Charging PORTS are used") == ["charg", "port", "used"]


def test_bm25_dense_and_hybrid_find_the_obvious_chunk(index):
    for method in ("bm25", "dense", "hybrid"):
        hits = index.search("charging port malware", k=3, method=method)
        assert hits[0].id == "d/b" and hits[0].rank == 1 and hits[0].method == method


def test_hybrid_is_reciprocal_rank_fusion(index):
    hits = index.search_hybrid("UPI PIN money", k=3)
    assert hits[0].id == "d/a"
    # a document ranked 1st by both lists scores 2/(60+1)
    assert hits[0].score == pytest.approx(2 / 61)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_save_and_load_roundtrip(index, tmp_path):
    index.save(tmp_path)
    loaded = _StubIndex.load(tmp_path)
    assert [c["id"] for c in loaded.chunks] == [c["id"] for c in CHUNKS]
    assert np.allclose(loaded.embeddings, index.embeddings)
    assert loaded.search("loan fee", 1, "bm25")[0].id == "d/c"


def test_load_without_index_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.retrieval.index"):
        GuidanceIndex.load(tmp_path)


def test_manual_markdown_documents_are_chunked_by_heading(tmp_path):
    md = tmp_path / "npci.md"
    md.write_text(
        "doc_id: NPCI-X\ntitle: NPCI safety page\nurl: https://example.org/x\naccessed: 2026-12-26\n\n"
        "## PIN safety\nNever share your PIN.\n\n## Collect requests\nA PIN is only for paying.\n",
        encoding="utf-8",
    )
    chunks = parse_manual_markdown(md)
    assert [c["id"] for c in chunks] == ["NPCI-X/pin-safety", "NPCI-X/collect-requests"]
    assert chunks[0]["accessed"] == "2026-12-26" and chunks[0]["url"] == "https://example.org/x"


def test_manual_markdown_requires_source_details(tmp_path):
    md = tmp_path / "bad.md"
    md.write_text("doc_id: X\ntitle: T\n\n## A\ntext\n", encoding="utf-8")
    with pytest.raises(ValueError, match="url"):
        parse_manual_markdown(md)


# ---- context -----------------------------------------------------------------

def test_context_has_source_ids_and_readme_evidence_format(index):
    g = InMemoryGraph()
    g.add_case(CaseRecord.from_text("CASE-014", "pay kyc-update@examplebank", "fake_kyc"))
    g.add_case(CaseRecord.from_text("CASE-032", "pay KYC-Update@ExampleBank", "fake_kyc"))
    ctx = build_context("Pay Rs 10 to kyc-update@examplebank, never share UPI PIN to receive money", index, g, k=2)
    assert [i["id"] for i in ctx.graph_items] == ["G1"]
    assert [i["id"] for i in ctx.guidance_items] == ["R1", "R2"]
    assert ctx.source_ids == {"G1", "R1", "R2"}
    graph_ev, guide_ev = ctx.evidence[0], ctx.evidence[1]
    assert graph_ev["source"] == "graph" and "2 earlier cases" in graph_ev["detail"]
    assert guide_ev["source"] == "guidance" and guide_ev["citation"] == "Doc, A"
    rendered = ctx.render()
    assert rendered.startswith("[G1] Graph:") and "[R1] Doc, A" in rendered
    assert "kyc-update" not in graph_ev["detail"]  # masked
    assert ctx.guidance_top_score is not None


def test_context_without_index_or_graph_is_empty_not_an_error():
    ctx = build_context("hello", None, None)
    assert ctx.evidence == [] and ctx.render() == "(no evidence retrieved)"


# ---- the real corpus (skipped if it has not been built) -------------------------

CHUNK_FILE = ROOT / "data" / "processed" / "guidance_chunks.json"


@pytest.mark.skipif(not CHUNK_FILE.exists(), reason="run python -m src.retrieval.ingest")
def test_real_chunks_are_citable():
    chunks = json.loads(CHUNK_FILE.read_text(encoding="utf-8"))
    assert len(chunks) > 50
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert c["url"].startswith("http") and c["accessed"] and c["citation"] and len(c["text"]) > 40
    assert "RBI-BEAWARE/A3/precautions" in ids
