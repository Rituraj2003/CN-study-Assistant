"""Pipeline step functions with built-in per-step timing traces."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from src.agent.guardrails import (
    classify_query_with_llm,
    detect_prompt_injection,
    verify_output_grounding,
)
from src.agent.prompts import (
    CN_SYNTHESIZER_SYSTEM,
    GENERAL_CN_FALLBACK_SYSTEM,
    GRADE_AND_REWRITE_SYSTEM,
)
from src.agent.state import CNState
from src.config import RETRIEVAL_TOP_K, get_llm
from src.ingest.index import hybrid_search
from src.observability.tracer import log_trace


class GradeAndRewriteResult(BaseModel):
    relevant_chunk_ids: list[str] = Field(
        default_factory=list,
        description="IDs of retrieved chunks that help answer the question.",
    )
    has_sufficient_context: bool = Field(
        description="True if at least one chunk is genuinely relevant."
    )
    rewritten_query: str = Field(
        default="",
        description="Expanded CN search query if context was insufficient.",
    )


def _extract_text(content: Any) -> str:
    """Normalize string or list-of-blocks LLM responses into clean Markdown text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p).strip()
    return str(content)


def _append_step(
    state: CNState,
    node_name: str,
    start_ts: float,
    detail: str,
) -> list[dict[str, Any]]:
    duration_ms = round((time.perf_counter() - start_ts) * 1000, 1)
    steps = list(state.get("trace_steps", []))
    steps.append({"node": node_name, "duration_ms": duration_ms, "detail": detail})
    return steps


def input_guardrail_node(state: CNState) -> dict[str, Any]:
    t0 = time.perf_counter()
    question = state["question"].strip()

    is_injected, inj_reason = detect_prompt_injection(question)
    if is_injected:
        return {
            "active_query": question,
            "is_safe": False,
            "is_cn_related": False,
            "intent": "off_topic",
            "guardrail_reason": inj_reason,
            "status": "refused_injection",
            "trace_steps": _append_step(state, "input_guardrail", t0, "Blocked prompt injection"),
        }

    result = classify_query_with_llm(question)
    if result is None:
        raise RuntimeError("Input guardrail classifier returned empty structured output.")
    if not result.is_safe:
        status = "refused_injection"
    elif not result.is_cn_related:
        status = "refused_scope"
    else:
        status = "in_progress"

    return {
        "active_query": question,
        "is_safe": result.is_safe,
        "is_cn_related": result.is_cn_related,
        "intent": result.intent,
        "guardrail_reason": result.reason,
        "status": status,
        "retry_count": 0,
        "trace_steps": _append_step(
            state,
            "input_guardrail",
            t0,
            f"safe={result.is_safe}, cn={result.is_cn_related}, intent={result.intent}",
        ),
    }


def refusal_node(state: CNState) -> dict[str, Any]:
    t0 = time.perf_counter()
    if state.get("status") == "refused_injection":
        msg = (
            "I cannot process instructions that try to override assistant rules. "
            "Please ask a Computer Networks question."
        )
    else:
        msg = (
            "I am a Computer Networks study assistant, so I can only help with "
            "Computer Networks topics (such as protocols, routing, transport, link layer, or lab concepts)."
        )

    return {
        "answer": msg,
        "citations": [],
        "grounding_ok": True,
        "trace_steps": _append_step(state, "refusal", t0, state.get("status", "refused")),
    }


def retrieve_node(state: CNState) -> dict[str, Any]:
    t0 = time.perf_counter()
    query = state.get("active_query") or state["question"]
    docs = hybrid_search(query, top_k=RETRIEVAL_TOP_K)
    return {
        "retrieved_docs": docs,
        "trace_steps": _append_step(
            state,
            "retrieve",
            t0,
            f"Fetched {len(docs)} hybrid chunks for: {query[:60]}",
        ),
    }


def grade_documents_node(state: CNState) -> dict[str, Any]:
    t0 = time.perf_counter()
    retrieved = state.get("retrieved_docs", [])
    if not retrieved:
        return {
            "relevant_docs": [],
            "relevance_status": "insufficient",
            "trace_steps": _append_step(state, "grade_documents", t0, "No chunks retrieved"),
        }

    formatted_chunks = "\n\n".join(
        f"[chunk_id={d['chunk_id']} | source={d['metadata'].get('source_file')} | p.{d['metadata'].get('page')}]\n{d['text'][:700]}"
        for d in retrieved
    )

    llm = get_llm(temperature=0.0).with_structured_output(GradeAndRewriteResult)
    grade: GradeAndRewriteResult | None = llm.invoke(
        [
            {"role": "system", "content": GRADE_AND_REWRITE_SYSTEM},
            {
                "role": "user",
                "content": f"Question: {state['question']}\n\nRetrieved chunks:\n{formatted_chunks}",
            },
        ]
    )

    if grade is None:
        return {
            "relevant_docs": [],
            "relevance_status": "insufficient",
            "active_query": state.get("active_query", state["question"]),
            "trace_steps": _append_step(
                state,
                "grade_documents",
                t0,
                "Grader returned empty structured output (insufficient)",
            ),
        }

    wanted_ids = set(grade.relevant_chunk_ids)
    relevant = [d for d in retrieved if d["chunk_id"] in wanted_ids]

    if grade.has_sufficient_context and not relevant:
        relevant = retrieved[:3]

    status = "relevant" if (grade.has_sufficient_context and relevant) else "insufficient"
    next_query = grade.rewritten_query.strip() if status == "insufficient" else state.get("active_query", "")

    return {
        "relevant_docs": relevant,
        "relevance_status": status,
        "active_query": next_query or state.get("active_query", state["question"]),
        "trace_steps": _append_step(
            state,
            "grade_documents",
            t0,
            f"{len(relevant)}/{len(retrieved)} relevant ({status})",
        ),
    }


def rewrite_query_node(state: CNState) -> dict[str, Any]:
    t0 = time.perf_counter()
    retries = int(state.get("retry_count", 0)) + 1
    rewritten = state.get("active_query", state["question"])
    return {
        "retry_count": retries,
        "trace_steps": _append_step(
            state,
            "rewrite_query",
            t0,
            f"Retry #{retries} -> {rewritten[:70]}",
        ),
    }


def no_context_fallback_node(state: CNState) -> dict[str, Any]:
    t0 = time.perf_counter()
    intent = state.get("intent", "conceptual")
    llm = get_llm(temperature=0.1)
    response = llm.invoke(
        [
            {"role": "system", "content": GENERAL_CN_FALLBACK_SYSTEM},
            {
                "role": "user",
                "content": f"Question type: {intent}\nStudent question: {state['question']}",
            },
        ]
    )
    answer_text = _extract_text(response.content)
    return {
        "answer": answer_text,
        "citations": [],
        "grounding_ok": False,
        "status": "answered_general_cn",
        "trace_steps": _append_step(
            state,
            "no_context_fallback",
            t0,
            "Answered with labeled general CN fallback (not in course files)",
        ),
    }


def generate_answer_node(state: CNState) -> dict[str, Any]:
    t0 = time.perf_counter()
    relevant = state.get("relevant_docs", [])
    intent = state.get("intent", "conceptual")

    context_blocks = "\n\n".join(
        f'<doc source="{d["metadata"].get("source_file")}" page="{d["metadata"].get("page")}" topic="{d["metadata"].get("cn_topic")}">\n{d["text"]}\n</doc>'
        for d in relevant
    )

    user_prompt = (
        f"Question type: {intent}\n"
        f"Student question: {state['question']}\n\n"
        f"<context>\n{context_blocks}\n</context>"
    )

    llm = get_llm(temperature=0.1)
    response = llm.invoke(
        [
            {"role": "system", "content": CN_SYNTHESIZER_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
    )
    answer_text = _extract_text(response.content)

    return {
        "answer": answer_text,
        "status": "answered",
        "trace_steps": _append_step(
            state,
            "generate_answer",
            t0,
            f"Synthesized from {len(relevant)} chunks",
        ),
    }


def output_guardrail_node(state: CNState) -> dict[str, Any]:
    t0 = time.perf_counter()
    checked_answer, citations, grounding_ok = verify_output_grounding(
        state.get("answer", ""),
        state.get("relevant_docs", []),
    )
    return {
        "answer": checked_answer,
        "citations": citations,
        "grounding_ok": grounding_ok,
        "trace_steps": _append_step(
            state,
            "output_guardrail",
            t0,
            f"citations={len(citations)}, grounding_ok={grounding_ok}",
        ),
    }


def _summarize_chunks_for_trace(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract chunk metadata, retrieval scores, and a short snippet for backend logs."""
    summary: list[dict[str, Any]] = []
    for d in docs:
        meta = d.get("metadata", {})
        text = d.get("text", "")
        summary.append(
            {
                "chunk_id": d.get("chunk_id"),
                "source_file": meta.get("source_file"),
                "page": meta.get("page"),
                "cn_topic": meta.get("cn_topic"),
                "matched_by": d.get("matched_by"),
                "vector_rank": d.get("vector_rank"),
                "vector_distance": d.get("vector_distance"),
                "bm25_rank": d.get("bm25_rank"),
                "bm25_score": d.get("bm25_score"),
                "rrf_score": d.get("rrf_score"),
                "text_preview": text[:220].replace("\n", " "),
            }
        )
    return summary


def finalize_trace_node(state: CNState) -> dict[str, Any]:
    started_at = float(state.get("started_at", time.perf_counter()))
    total_ms = round((time.perf_counter() - started_at) * 1000, 1)

    retrieved_summary = _summarize_chunks_for_trace(state.get("retrieved_docs", []))
    relevant_summary = _summarize_chunks_for_trace(state.get("relevant_docs", []))

    log_trace(
        {
            "question": state.get("question", ""),
            "active_query": state.get("active_query", ""),
            "is_cn_related": state.get("is_cn_related", False),
            "is_safe": state.get("is_safe", True),
            "intent": state.get("intent", ""),
            "guardrail_reason": state.get("guardrail_reason", ""),
            "retry_count": state.get("retry_count", 0),
            "retrieved_count": len(retrieved_summary),
            "retrieved_chunks": retrieved_summary,
            "relevant_count": len(relevant_summary),
            "relevant_chunks": relevant_summary,
            "answer": state.get("answer", ""),
            "citations": state.get("citations", []),
            "grounding_ok": state.get("grounding_ok", False),
            "status": state.get("status", "unknown"),
            "error": state.get("error", ""),
            "total_ms": total_ms,
            "steps": state.get("trace_steps", []),
        }
    )
    return {}
