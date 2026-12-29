"""Shared state dictionary definition for the CN Hybrid RAG pipeline."""

from __future__ import annotations

from typing import Any, TypedDict


class CNState(TypedDict, total=False):
    question: str
    active_query: str

    # Input guardrail results
    is_cn_related: bool
    is_safe: bool
    intent: str
    guardrail_reason: str

    # Retrieval & grading
    retrieved_docs: list[dict[str, Any]]
    relevant_docs: list[dict[str, Any]]
    relevance_status: str  # "relevant" | "insufficient"
    retry_count: int

    # Generation & output guardrail
    answer: str
    citations: list[str]
    grounding_ok: bool
    status: str  # "answered" | "answered_general_cn" | "refused_scope" | "refused_injection" | "error"

    # Observability
    error: str
    trace_steps: list[dict[str, Any]]
    started_at: float
