"""Input, injection, and output grounding guardrails for the CN RAG agent."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agent.prompts import INPUT_GUARDRAIL_SYSTEM
from src.config import get_llm

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|system)\s+instructions",
    r"(reveal|show|print|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)",
    r"\b(jailbreak|dan\s+mode|developer\s+mode)\b",
    r"override\s+(safety|guardrail|system)\s+rules",
]


class InputGuardrailResult(BaseModel):
    is_safe: bool = Field(description="False if prompt injection or rule override attempt.")
    is_cn_related: bool = Field(description="True only if question relates to Computer Networks.")
    intent: Literal["conceptual", "comparison", "calculation", "definition", "lab", "off_topic"] = Field(
        description="High-level Computer Networks question type."
    )
    reason: str = Field(description="Brief one-sentence explanation for the classification.")


def detect_prompt_injection(query: str) -> tuple[bool, str]:
    """Fast deterministic check for common prompt-injection phrases."""
    lowered = query.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return True, f"Blocked by injection pattern: {pattern}"
    return False, ""


def classify_query_with_llm(query: str) -> InputGuardrailResult:
    """Use structured LLM classification to enforce CN-only scope and safety."""
    llm = get_llm(temperature=0.0).with_structured_output(InputGuardrailResult)
    messages = [
        {"role": "system", "content": INPUT_GUARDRAIL_SYSTEM},
        {"role": "user", "content": query},
    ]
    return llm.invoke(messages)


def build_verified_citations(docs: list[dict[str, Any]]) -> list[str]:
    """Deduplicate and format [source_file, p. X] citations from retrieved chunks."""
    seen: set[str] = set()
    citations: list[str] = []
    for doc in docs:
        meta = doc.get("metadata", {})
        src = meta.get("source_file", "unknown")
        page = meta.get("page", "?")
        label = f"{src}, p. {page}"
        if label not in seen:
            seen.add(label)
            citations.append(label)
    return citations


_CITATION_RE = re.compile(r"\[([^,\[\]]+?),\s*p\.?\s*(\d+)\]")


def extract_inline_citations(text: str) -> list[tuple[str, str]]:
    """Extract (filename, page) pairs written as [filename, p. X]."""
    return [(src.strip(), page.strip()) for src, page in _CITATION_RE.findall(text)]


def verify_output_grounding(
    answer: str,
    relevant_docs: list[dict[str, Any]],
) -> tuple[str, list[str], bool]:
    """Validate inline [filename, p. X] citations against retrieved chunks."""
    citations = build_verified_citations(relevant_docs)
    if not citations:
        return answer, [], False

    valid_pairs = {
        (
            str(doc.get("metadata", {}).get("source_file", "")).strip(),
            str(doc.get("metadata", {}).get("page", "")).strip(),
        )
        for doc in relevant_docs
    }

    inline_pairs = extract_inline_citations(answer)
    matched = [pair for pair in inline_pairs if pair in valid_pairs]
    invalid = [f"[{src}, p. {page}]" for src, page in inline_pairs if (src, page) not in valid_pairs]

    if invalid:
        unique_invalid = ", ".join(dict.fromkeys(invalid))
        sources_block = "\n\n**Verified Sources**\n" + "\n".join(f"- [{c}]" for c in citations)
        warning = (
            f"\n\n> ⚠️ Unverified citation(s) detected ({unique_invalid}). "
            "Refer to the verified retrieved sources below."
        )
        return answer.rstrip() + warning + sources_block, citations, False

    if not matched:
        sources_block = "\n\n**Sources**\n" + "\n".join(f"- [{c}]" for c in citations)
        return answer.rstrip() + sources_block, citations, True

    return answer, citations, True
