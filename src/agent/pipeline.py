"""Plain-Python orchestration pipeline for the Computer Networks Hybrid RAG assistant."""

from __future__ import annotations

import time
from typing import Any

from src.agent.nodes import (
    finalize_trace_node,
    generate_answer_node,
    grade_documents_node,
    input_guardrail_node,
    no_context_fallback_node,
    output_guardrail_node,
    refusal_node,
    retrieve_node,
    rewrite_query_node,
)
from src.agent.state import CNState
from src.config import MAX_QUERY_RETRIES


def run_cn_agent(question: str) -> dict[str, Any]:
    """Execute the CN Hybrid RAG workflow using straightforward Python control flow."""
    started_at = time.perf_counter()
    state: CNState = {
        "question": question,
        "trace_steps": [],
        "started_at": started_at,
    }

    try:
        state.update(input_guardrail_node(state))
        if not state.get("is_safe", False) or not state.get("is_cn_related", False):
            state.update(refusal_node(state))
            return dict(state)

        for attempt in range(MAX_QUERY_RETRIES + 1):
            state.update(retrieve_node(state))
            state.update(grade_documents_node(state))
            if state.get("relevance_status") == "relevant":
                break
            if attempt < MAX_QUERY_RETRIES:
                state.update(rewrite_query_node(state))

        if state.get("relevance_status") != "relevant":
            state.update(no_context_fallback_node(state))
            return dict(state)

        state.update(generate_answer_node(state))
        state.update(output_guardrail_node(state))
        return dict(state)
    except Exception as exc:
        total_ms = round((time.perf_counter() - started_at) * 1000, 1)
        error_msg = f"{type(exc).__name__}: {exc}"
        steps = list(state.get("trace_steps", []))
        steps.append({"node": "error_handler", "duration_ms": total_ms, "detail": error_msg})
        state.update(
            {
                "status": "error",
                "error": error_msg,
                "answer": "Sorry, I ran into a temporary issue while answering your question. Please try again in a moment.",
                "citations": [],
                "grounding_ok": False,
                "trace_steps": steps,
            }
        )
        return dict(state)
    finally:
        finalize_trace_node(state)
