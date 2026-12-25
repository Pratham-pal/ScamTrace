"""Build and save the guidance search index.

    python -m src.retrieval.ingest     # once: documents -> chunks
    python -m src.retrieval.index      # chunks -> BM25 + embedding index in models/guidance_index/
"""
from __future__ import annotations

from src.retrieval.ingest import OUT as CHUNKS_PATH, build_chunks
from src.retrieval.search import INDEX_DIR, GuidanceIndex

if __name__ == "__main__":
    if not CHUNKS_PATH.exists():
        import json
        CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
        CHUNKS_PATH.write_text(json.dumps(build_chunks(), ensure_ascii=False, indent=1), encoding="utf-8")
    index = GuidanceIndex.build()
    index.save()
    print(f"indexed {len(index.chunks)} chunks with {index.model_name} -> {INDEX_DIR}")
