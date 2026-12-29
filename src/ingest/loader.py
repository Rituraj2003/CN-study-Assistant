"""Load and deduplicate Computer Networks PDFs (and optional PPTX slides)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from src.config import CN_DOCS_DIR


TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Application Layer": ("http", "https", "dns", "smtp", "imap", "ftp", "dhcp", "socket", "p2p"),
    "Transport Layer": ("tcp", "udp", "rdt", "go-back-n", "selective repeat", "congestion", "cwnd", "syn", "ack", "flow control"),
    "Network Layer": ("ipv4", "ipv6", "cidr", "subnet", "nat", "ospf", "bgp", "rip", "dijkstra", "routing", "icmp", "forwarding"),
    "Link Layer": ("mac", "arp", "csma", "ethernet", "crc", "aloha", "vlan", "switch", "802.11", "frame"),
    "Lab & IPC": ("fifo", "pipe", "ipc", "fork", "shm", "semaphore", "lab", "wireshark"),
}


@dataclass
class LoadReport:
    """Summary of what was loaded or skipped during document scanning."""

    files_found: int = 0
    files_loaded: int = 0
    duplicates_skipped: list[str] = field(default_factory=list)
    empty_pages_skipped: int = 0
    errors: list[str] = field(default_factory=list)
    loaded_files: list[dict[str, str | int]] = field(default_factory=list)


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def infer_cn_topic(filename: str, text: str) -> str:
    """Assign a coarse Computer Networks layer/topic tag using keyword matching."""
    haystack = f"{filename} {text[:1200]}".lower()
    best_topic = "General CN"
    best_hits = 0
    for topic, keywords in TOPIC_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in haystack)
        if hits > best_hits:
            best_hits = hits
            best_topic = topic
    return best_topic


def _should_skip_path(path: Path) -> bool:
    parts = set(path.parts)
    if "cn-rag-app" in parts or ".git" in parts or "__pycache__" in parts or ".venv" in parts:
        return True
    if path.name.startswith("~$") or path.name.startswith("."):
        return True
    return False


def _extract_pdf(path: Path, rel_path: str, report: LoadReport) -> list[Document]:
    docs: list[Document] = []
    pdf = pymupdf.open(path)
    try:
        pages_added = 0
        for page_idx in range(len(pdf)):
            raw_text = pdf[page_idx].get_text("text", sort=True)
            cleaned = _clean_text(raw_text)
            if len(cleaned) < 25:
                report.empty_pages_skipped += 1
                continue
            page_num = page_idx + 1
            topic = infer_cn_topic(path.name, cleaned)
            docs.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "source_file": path.name,
                        "rel_path": rel_path,
                        "page": page_num,
                        "doc_type": "pdf",
                        "cn_topic": topic,
                    },
                )
            )
            pages_added += 1
        report.loaded_files.append(
            {"file": rel_path, "type": "pdf", "pages": pages_added}
        )
    finally:
        pdf.close()
    return docs


def _extract_pptx(path: Path, rel_path: str, report: LoadReport) -> list[Document]:
    from pptx import Presentation

    docs: list[Document] = []
    prs = Presentation(path)
    slides_added = 0
    for slide_idx, slide in enumerate(prs.slides, start=1):
        lines: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    txt = p.text.strip()
                    if txt:
                        lines.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                    if any(cells):
                        lines.append(" | ".join(cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"Notes: {notes}")

        cleaned = _clean_text("\n".join(lines))
        if len(cleaned) < 20:
            report.empty_pages_skipped += 1
            continue
        topic = infer_cn_topic(path.name, cleaned)
        docs.append(
            Document(
                page_content=cleaned,
                metadata={
                    "source_file": path.name,
                    "rel_path": rel_path,
                    "page": slide_idx,
                    "doc_type": "pptx",
                    "cn_topic": topic,
                },
            )
        )
        slides_added += 1

    report.loaded_files.append(
        {"file": rel_path, "type": "pptx", "pages": slides_added}
    )
    return docs


def load_cn_documents(
    docs_dir: Path = CN_DOCS_DIR,
    include_pptx: bool = False,
) -> tuple[list[Document], LoadReport]:
    """Discover, deduplicate, and extract all Computer Networks documents."""
    report = LoadReport()
    extensions = {".pdf"}
    if include_pptx:
        extensions.add(".pptx")

    candidates = sorted(
        p for p in docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions and not _should_skip_path(p)
    )
    report.files_found = len(candidates)

    seen_hashes: dict[str, str] = {}
    all_docs: list[Document] = []

    for path in candidates:
        rel_path = str(path.relative_to(docs_dir))
        try:
            digest = _file_sha256(path)
            if digest in seen_hashes:
                report.duplicates_skipped.append(f"{rel_path} (duplicate of {seen_hashes[digest]})")
                continue
            seen_hashes[digest] = rel_path

            if path.suffix.lower() == ".pdf":
                all_docs.extend(_extract_pdf(path, rel_path, report))
            elif path.suffix.lower() == ".pptx":
                all_docs.extend(_extract_pptx(path, rel_path, report))
            report.files_loaded += 1
        except Exception as exc:
            report.errors.append(f"{rel_path}: {exc}")

    return all_docs, report
