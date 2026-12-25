"""Hybrid guidance search: BM25 + sentence embeddings, merged with reciprocal rank fusion.

    index = GuidanceIndex.load()                  # after: python -m src.retrieval.index
    hits = index.search("someone asked me for my UPI PIN to send money", k=5)
    for h in hits: print(h.rank, h.chunk["citation"])

Design choices fixed in advance (not tuned on the evaluation queries):
    * BM25Okapi with default k1/b, lower-cased tokens, a small stop list, light stemming
    * embeddings: sentence-transformers/all-MiniLM-L6-v2, L2-normalised, cosine via inner product
    * fusion: reciprocal rank fusion with k = 60 over the top 20 of each ranking
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = ROOT / "data" / "processed" / "guidance_chunks.json"
INDEX_DIR = ROOT / "models" / "guidance_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60
CANDIDATES = 20

_STOP = frozenset(
    "a an and are as at be but by for from has have he her his i if in into is it its me my of on or our she so "
    "than that the their them then there these they this to up was we were what when which who will with you your "
    "do does did not no can could should would may might shall also any all".split()
)


def _stem(tok: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            return tok[: -len(suffix)]
    return tok


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk: dict
    score: float
    rank: int          # 1-based
    method: str        # "bm25" | "dense" | "hybrid"

    @property
    def id(self) -> str:
        return self.chunk["id"]


class GuidanceIndex:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray | None = None, model_name: str = EMBEDDING_MODEL):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.model_name = model_name
        self._ids = [c["id"] for c in chunks]
        self._bm25 = BM25Okapi([tokenize(c["retrieval_text"]) for c in chunks])
        self._model = None
        self.embeddings = embeddings
        self._faiss = None
        if embeddings is not None:
            self._build_faiss()

    # -- construction -------------------------------------------------------

    @classmethod
    def build(cls, chunks: list[dict] | None = None, model_name: str = EMBEDDING_MODEL) -> "GuidanceIndex":
        chunks = chunks if chunks is not None else json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        self = cls(chunks, None, model_name)
        self.embeddings = self._encode([c["retrieval_text"] for c in chunks])
        self._build_faiss()
        return self

    def _build_faiss(self) -> None:
        try:
            import faiss

            index = faiss.IndexFlatIP(self.embeddings.shape[1])
            index.add(np.ascontiguousarray(self.embeddings, dtype=np.float32))
            self._faiss = index
        except ImportError:  # numpy fallback, same result for exact search
            self._faiss = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._get_model().encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def save(self, directory: Path = INDEX_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        (directory / "meta.json").write_text(json.dumps({
            "embedding_model": self.model_name, "n_chunks": len(self.chunks), "rrf_k": RRF_K, "candidates": CANDIDATES,
        }, indent=2))

    @classmethod
    def load(cls, directory: Path = INDEX_DIR) -> "GuidanceIndex":
        if not (directory / "embeddings.npy").exists():
            raise FileNotFoundError(f"No index at {directory}. Run: python -m src.retrieval.index")
        meta = json.loads((directory / "meta.json").read_text())
        chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        return cls(chunks, np.load(directory / "embeddings.npy"), meta["embedding_model"])

    # -- search -------------------------------------------------------------

    def _rank_bm25(self, query: str, n: int) -> list[tuple[int, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:n]
        # documents that share no word with the query have score 0: they carry no ranking information
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _rank_dense(self, query: str, n: int) -> list[tuple[int, float]]:
        q = self._encode([query])
        if self._faiss is not None:
            scores, idx = self._faiss.search(q, min(n, len(self.chunks)))
            return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        sims = (self.embeddings @ q[0])
        order = np.argsort(-sims, kind="stable")[:n]
        return [(int(i), float(sims[i])) for i in order]

    def _hits(self, ranked: list[tuple[int, float]], k: int, method: str) -> list[Hit]:
        return [Hit(self.chunks[i], s, r, method) for r, (i, s) in enumerate(ranked[:k], start=1)]

    def search_bm25(self, query: str, k: int = 5) -> list[Hit]:
        return self._hits(self._rank_bm25(query, k), k, "bm25")

    def search_dense(self, query: str, k: int = 5) -> list[Hit]:
        return self._hits(self._rank_dense(query, k), k, "dense")

    def search_hybrid(self, query: str, k: int = 5, candidates: int = CANDIDATES, rrf_k: int = RRF_K) -> list[Hit]:
        fused: dict[int, float] = {}
        for ranked in (self._rank_bm25(query, candidates), self._rank_dense(query, candidates)):
            for rank, (i, _) in enumerate(ranked, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank)
        order = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        return self._hits(order, k, "hybrid")

    def search(self, query: str, k: int = 5, method: str = "hybrid") -> list[Hit]:
        return {"bm25": self.search_bm25, "dense": self.search_dense, "hybrid": self.search_hybrid}[method](query, k)
