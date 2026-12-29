"""Local Chroma vector store + BM25 hybrid index with Reciprocal Rank Fusion."""

from __future__ import annotations

import json
import os
import pickle
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from rank_bm25 import BM25Okapi

from src.config import (
    BM25_PATH,
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CN_DOCS_DIR,
    DATA_DIR,
    MANIFEST_PATH,
    RETRIEVAL_TOP_K,
)
from src.ingest.chunker import chunk_documents
from src.ingest.loader import load_cn_documents

_CLIENT_CACHE: dict[str, Any] = {}
_EMBED_FN: DefaultEmbeddingFunction | None = None
_BM25_CACHE: dict[str, Any] = {"path": None, "mtime": None, "bundle": None}


def _tokenize(text: str) -> list[str]:
    """Tokenize while keeping protocol names/numbers like 802.11, csma/cd, syn-ack."""
    return re.findall(r"[a-z0-9_./-]+", text.lower())


def clear_retrieval_cache() -> None:
    """Reset cached Chroma client and BM25 index."""
    _CLIENT_CACHE.clear()
    _BM25_CACHE.update({"path": None, "mtime": None, "bundle": None})


def _get_chroma_client():
    global _EMBED_FN
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = str(CHROMA_DIR.resolve())
    client = _CLIENT_CACHE.get(cache_key)
    if client is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _CLIENT_CACHE[cache_key] = client
    if _EMBED_FN is None:
        _EMBED_FN = DefaultEmbeddingFunction()
    return client, _EMBED_FN


def _load_bm25_bundle() -> dict[str, Any]:
    path_key = str(BM25_PATH.resolve())
    mtime = BM25_PATH.stat().st_mtime
    if (
        _BM25_CACHE["path"] == path_key
        and _BM25_CACHE["mtime"] == mtime
        and _BM25_CACHE["bundle"] is not None
    ):
        return _BM25_CACHE["bundle"]

    with BM25_PATH.open("rb") as f:
        bundle = pickle.load(f)
    _BM25_CACHE.update({"path": path_key, "mtime": mtime, "bundle": bundle})
    return bundle


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, target)


def _atomic_write_text(target: Path, text: str) -> None:
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, target)


def build_index(include_pptx: bool = False) -> dict[str, Any]:
    """Load CN files, chunk them, and atomically rebuild Chroma + BM25 indexes."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_docs, report = load_cn_documents(CN_DOCS_DIR, include_pptx=include_pptx)
    chunks = chunk_documents(raw_docs)
    if not chunks:
        error_summary = "; ".join(report.errors) if report.errors else "no extractable text found"
        raise ValueError(f"Index rebuild aborted ({error_summary}). Existing index was preserved.")

    client, embed_fn = _get_chroma_client()
    new_collection_name = f"{CHROMA_COLLECTION_NAME}_{int(time.time() * 1000)}"
    collection = client.create_collection(
        name=new_collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    try:
        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            collection.add(
                ids=[c.metadata["chunk_id"] for c in batch],
                documents=[c.page_content for c in batch],
                metadatas=[c.metadata for c in batch],
            )
    except Exception:
        # Clean up incomplete staging collection so the old index remains intact
        try:
            client.delete_collection(new_collection_name)
        except Exception:
            pass
        raise

    bm25_records = [
        {
            "chunk_id": c.metadata["chunk_id"],
            "text": c.page_content,
            "metadata": c.metadata,
        }
        for c in chunks
    ]
    tokenized_corpus = [_tokenize(r["text"]) for r in bm25_records]
    bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    _atomic_write_bytes(BM25_PATH, pickle.dumps({"bm25": bm25, "records": bm25_records}))

    manifest = {
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "collection_name": new_collection_name,
        "include_pptx": include_pptx,
        "files_found": report.files_found,
        "files_loaded": report.files_loaded,
        "total_pages": len(raw_docs),
        "total_chunks": len(chunks),
        "duplicates_skipped": report.duplicates_skipped,
        "empty_pages_skipped": report.empty_pages_skipped,
        "errors": report.errors,
        "loaded_files": report.loaded_files,
    }
    _atomic_write_text(MANIFEST_PATH, json.dumps(manifest, indent=2))

    # Remove older CN collections only after the new manifest cutover succeeds
    for existing in client.list_collections():
        name = existing.name if hasattr(existing, "name") else str(existing)
        if name != new_collection_name and name.startswith(CHROMA_COLLECTION_NAME):
            try:
                client.delete_collection(name)
            except Exception:
                pass

    clear_retrieval_cache()
    return manifest


def get_index_manifest() -> dict[str, Any] | None:
    """Return the saved index manifest, or None if not indexed yet."""
    if not MANIFEST_PATH.exists():
        return None
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def _get_active_collection_name() -> str:
    manifest = get_index_manifest()
    if manifest and manifest.get("collection_name"):
        return str(manifest["collection_name"])
    return CHROMA_COLLECTION_NAME


def hybrid_search(
    query: str,
    top_k: int = RETRIEVAL_TOP_K,
    mode: str = "hybrid",
) -> list[dict[str, Any]]:
    """Retrieve CN chunks using 'dense', 'bm25', or 'hybrid' (RRF) mode."""
    if mode not in {"hybrid", "dense", "bm25"}:
        raise ValueError(f"Unsupported retrieval mode: {mode}")
    if not CHROMA_DIR.exists() or not BM25_PATH.exists():
        return []

    bm25_bundle = _load_bm25_bundle()
    bm25: BM25Okapi | None = bm25_bundle.get("bm25")
    records: list[dict[str, Any]] = bm25_bundle.get("records", [])

    collection = None
    total_count = len(records)
    if mode in {"hybrid", "dense"}:
        client, embed_fn = _get_chroma_client()
        collection_name = _get_active_collection_name()
        try:
            collection = client.get_collection(
                name=collection_name,
                embedding_function=embed_fn,
            )
            total_count = collection.count()
        except Exception:
            if mode == "dense":
                return []
            collection = None

    if total_count == 0:
        return []

    candidate_k = top_k if mode != "hybrid" else min(top_k * 2, total_count)
    candidate_k = min(candidate_k, total_count)

    # 1. Dense vector retrieval
    vec_hits: list[tuple[str, str, dict[str, Any], float | None]] = []
    if mode in {"hybrid", "dense"} and collection is not None:
        vec_res = collection.query(
            query_texts=[query],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )
        vec_ids = (vec_res.get("ids") or [[]])[0]
        vec_docs = (vec_res.get("documents") or [[]])[0]
        vec_metas = (vec_res.get("metadatas") or [[]])[0]
        vec_dists = (vec_res.get("distances") or [[]])[0]
        for cid, text, meta, dist in zip(vec_ids, vec_docs, vec_metas, vec_dists):
            vec_hits.append((cid, text, meta, round(float(dist), 5) if dist is not None else None))

    # 2. Sparse BM25 retrieval
    bm25_ranked: list[tuple[int, float]] = []
    if mode in {"hybrid", "bm25"} and bm25 is not None and records:
        q_tokens = _tokenize(query)
        scores = bm25.get_scores(q_tokens)
        scored = [(idx, float(sc)) for idx, sc in enumerate(scores) if sc > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        bm25_ranked = scored[:candidate_k]

    # Single-retriever modes return direct ranked results
    if mode == "dense":
        return [
            {
                "chunk_id": cid,
                "text": text,
                "metadata": meta,
                "vector_rank": rank,
                "vector_distance": dist,
                "bm25_rank": None,
                "bm25_score": None,
                "rrf_score": None,
                "matched_by": "vector",
            }
            for rank, (cid, text, meta, dist) in enumerate(vec_hits[:top_k], start=1)
        ]

    if mode == "bm25":
        return [
            {
                "chunk_id": records[rec_idx]["chunk_id"],
                "text": records[rec_idx]["text"],
                "metadata": records[rec_idx]["metadata"],
                "vector_rank": None,
                "vector_distance": None,
                "bm25_rank": rank,
                "bm25_score": round(score, 4),
                "rrf_score": None,
                "matched_by": "bm25",
            }
            for rank, (rec_idx, score) in enumerate(bm25_ranked[:top_k], start=1)
        ]

    # 3. Reciprocal Rank Fusion (RRF) for hybrid mode
    rrf_scores: dict[str, float] = {}
    doc_lookup: dict[str, dict[str, Any]] = {}
    match_sources: dict[str, set[str]] = {}
    rank_info: dict[str, dict[str, Any]] = {}
    rrf_k = 60

    for rank, (cid, text, meta, dist) in enumerate(vec_hits, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        doc_lookup[cid] = {"chunk_id": cid, "text": text, "metadata": meta}
        match_sources.setdefault(cid, set()).add("vector")
        rank_info.setdefault(cid, {})["vector_rank"] = rank
        rank_info[cid]["vector_distance"] = dist

    for rank, (rec_idx, bm25_score) in enumerate(bm25_ranked, start=1):
        rec = records[rec_idx]
        cid = rec["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        if cid not in doc_lookup:
            doc_lookup[cid] = {
                "chunk_id": cid,
                "text": rec["text"],
                "metadata": rec["metadata"],
            }
        match_sources.setdefault(cid, set()).add("bm25")
        rank_info.setdefault(cid, {})["bm25_rank"] = rank
        rank_info[cid]["bm25_score"] = round(bm25_score, 4)

    ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    results: list[dict[str, Any]] = []
    for cid in ranked_ids:
        item = doc_lookup[cid]
        info = rank_info.get(cid, {})
        results.append(
            {
                "chunk_id": cid,
                "text": item["text"],
                "metadata": item["metadata"],
                "vector_rank": info.get("vector_rank"),
                "vector_distance": info.get("vector_distance"),
                "bm25_rank": info.get("bm25_rank"),
                "bm25_score": info.get("bm25_score"),
                "rrf_score": round(rrf_scores[cid], 5),
                "matched_by": "+".join(sorted(match_sources.get(cid, set()))),
            }
        )
    return results
