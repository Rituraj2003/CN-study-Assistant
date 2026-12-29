"""Tests for document loading, deduplication, chunking, safe indexing, and retrieval modes."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from langchain_core.documents import Document

from src.ingest import index as index_mod
from src.ingest.chunker import chunk_documents
from src.ingest.loader import LoadReport, load_cn_documents


def _create_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def _configure_temp_index(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    docs_dir = tmp_path / "docs"
    data_dir = tmp_path / "data"
    docs_dir.mkdir()
    monkeypatch.setattr(index_mod, "CN_DOCS_DIR", docs_dir)
    monkeypatch.setattr(index_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(index_mod, "CHROMA_DIR", data_dir / "chroma")
    monkeypatch.setattr(index_mod, "BM25_PATH", data_dir / "bm25.pkl")
    monkeypatch.setattr(index_mod, "MANIFEST_PATH", data_dir / "manifest.json")
    index_mod.clear_retrieval_cache()
    return docs_dir


def test_load_deduplicates_and_ignores_temp_files(tmp_path: Path) -> None:
    docs_dir = tmp_path / "cn"
    sub_dir = docs_dir / "lab"
    sub_dir.mkdir(parents=True)

    _create_pdf(docs_dir / "tcp_notes.pdf", ["TCP congestion control uses slow start and cwnd."])
    # Exact byte-for-byte copy inside subdirectory
    (sub_dir / "tcp_copy.pdf").write_bytes((docs_dir / "tcp_notes.pdf").read_bytes())
    # Office temporary lock file should be skipped
    (docs_dir / "~$Chapter_1.pptx").write_text("temp lock", encoding="utf-8")

    docs, report = load_cn_documents(docs_dir, include_pptx=True)

    assert report.files_found == 2
    assert report.files_loaded == 1
    assert len(report.duplicates_skipped) == 1
    assert len(docs) == 1
    assert docs[0].metadata["source_file"] in {"tcp_notes.pdf", "tcp_copy.pdf"}
    assert docs[0].metadata["page"] == 1
    assert docs[0].metadata["cn_topic"] == "Transport Layer"


def test_chunk_documents_preserves_metadata_and_ids() -> None:
    long_text = " ".join(["Packet switching forwards frames across links."] * 40)
    doc = Document(
        page_content=long_text,
        metadata={"source_file": "net.pdf", "rel_path": "net.pdf", "page": 4, "cn_topic": "Network Layer"},
    )
    chunks = chunk_documents([doc], chunk_size=200, chunk_overlap=30)

    assert len(chunks) > 1
    assert all(c.metadata["source_file"] == "net.pdf" for c in chunks)
    assert all(c.metadata["page"] == 4 for c in chunks)
    assert chunks[0].metadata["chunk_id"] == "net.pdf::p4::c0"


def test_safe_index_rebuild_preserves_existing_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    docs_dir = _configure_temp_index(monkeypatch, tmp_path)
    _create_pdf(docs_dir / "ospf.pdf", ["OSPF uses link-state routing and Dijkstra shortest path."])

    manifest = index_mod.build_index(include_pptx=False)
    assert manifest["total_chunks"] == 1

    # Simulate an empty/failed extraction during rebuild
    monkeypatch.setattr(
        index_mod,
        "load_cn_documents",
        lambda *_args, **_kwargs: ([], LoadReport(files_found=1, files_loaded=0, errors=["corrupt.pdf: read error"])),
    )

    with pytest.raises(ValueError, match="Existing index was preserved"):
        index_mod.build_index(include_pptx=False)

    hits = index_mod.hybrid_search("OSPF Dijkstra", top_k=1, mode="hybrid")
    assert len(hits) == 1
    assert hits[0]["metadata"]["source_file"] == "ospf.pdf"


def test_dense_bm25_and_hybrid_retrieval_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    docs_dir = _configure_temp_index(monkeypatch, tmp_path)
    _create_pdf(
        docs_dir / "protocols.pdf",
        [
            "RFC 793 defines TCP three-way handshake using SYN, SYN-ACK, and ACK segments.",
            "HTTP is an application-layer protocol running over reliable transport.",
            "OSPF uses Dijkstra shortest-path routing inside an autonomous system.",
            "Ethernet uses CSMA/CD and MAC addresses on shared link-layer media.",
        ],
    )
    index_mod.build_index(include_pptx=False)

    dense_hits = index_mod.hybrid_search("reliable transport protocol", top_k=2, mode="dense")
    bm25_hits = index_mod.hybrid_search("RFC 793 SYN-ACK", top_k=2, mode="bm25")
    hybrid_hits = index_mod.hybrid_search("RFC 793 SYN-ACK", top_k=2, mode="hybrid")

    assert dense_hits and dense_hits[0]["matched_by"] == "vector"
    assert dense_hits[0]["vector_rank"] == 1

    assert bm25_hits and bm25_hits[0]["matched_by"] == "bm25"
    assert bm25_hits[0]["metadata"]["page"] == 1
    assert bm25_hits[0]["bm25_rank"] == 1

    assert hybrid_hits and hybrid_hits[0]["metadata"]["page"] == 1
    assert hybrid_hits[0]["rrf_score"] is not None

    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        index_mod.hybrid_search("TCP", mode="invalid")
