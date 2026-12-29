"""Backend-only JSONL trace logger, metrics summary, and CLI inspector."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from src.config import LOGS_DIR, TRACE_LOG_PATH


def log_trace(record: dict[str, Any]) -> None:
    """Append a single pipeline execution trace to logs/traces.jsonl."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **record,
    }
    with TRACE_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_traces(limit: int = 100) -> list[dict[str, Any]]:
    """Read the most recent traces (newest first)."""
    if not TRACE_LOG_PATH.exists():
        return []
    lines = TRACE_LOG_PATH.read_text(encoding="utf-8").splitlines()
    records: list[dict[str, Any]] = []
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(records) >= limit:
            break
    return records


def summarize_traces(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate observability and failure metrics across recorded runs."""
    total = len(traces)
    if total == 0:
        return {
            "total_queries": 0,
            "answered": 0,
            "answered_general_cn": 0,
            "blocked": 0,
            "no_context": 0,
            "errors": 0,
            "ungrounded_citations": 0,
            "rewrites": 0,
            "avg_latency_ms": 0.0,
        }

    answered = sum(1 for t in traces if t.get("status") == "answered")
    answered_general_cn = sum(1 for t in traces if t.get("status") == "answered_general_cn")
    blocked = sum(1 for t in traces if str(t.get("status", "")).startswith("refused"))
    no_context = sum(1 for t in traces if t.get("status") == "no_context")
    errors = sum(1 for t in traces if t.get("status") == "error")
    ungrounded = sum(
        1 for t in traces if t.get("status") == "answered" and t.get("grounding_ok") is False
    )
    rewrites = sum(1 for t in traces if int(t.get("retry_count", 0)) > 0)
    latencies = [float(t.get("total_ms", 0.0)) for t in traces]
    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

    return {
        "total_queries": total,
        "answered": answered,
        "answered_general_cn": answered_general_cn,
        "blocked": blocked,
        "no_context": no_context,
        "errors": errors,
        "ungrounded_citations": ungrounded,
        "rewrites": rewrites,
        "avg_latency_ms": avg_latency,
    }


def main() -> None:
    """Print backend metrics and recent failed/noteworthy queries to the terminal."""
    traces = load_traces(limit=200)
    summary = summarize_traces(traces)
    print("=== Backend Observability Summary ===")
    print(json.dumps(summary, indent=2))

    failures = [
        t for t in traces
        if t.get("status") in {"no_context", "answered_general_cn", "error"}
        or (t.get("status") == "answered" and t.get("grounding_ok") is False)
        or int(t.get("retry_count", 0)) > 0
    ]
    print(f"\n=== Needs Attention / Retried Queries ({len(failures)}) ===")
    for t in failures[:15]:
        print(
            f"- [{t.get('timestamp', '')}] status={t.get('status')} "
            f"retries={t.get('retry_count')} grounding_ok={t.get('grounding_ok')} "
            f"ms={t.get('total_ms')} | q={t.get('question', '')!r}"
        )
        if t.get("error"):
            print(f"    error: {t['error']}")
        if t.get("guardrail_reason"):
            print(f"    guardrail_reason: {t['guardrail_reason']}")


if __name__ == "__main__":
    main()
