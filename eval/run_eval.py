"""Evaluate Dense vs BM25 vs Hybrid retrieval on the 50-question Computer Networks dataset."""

from __future__ import annotations

import json
from typing import Any

from src.config import APP_DIR
from src.ingest.index import hybrid_search

EVAL_DATASET_PATH = APP_DIR / "eval" / "cn_eval.json"
EVAL_RESULTS_PATH = APP_DIR / "eval" / "results.json"


def _is_hit(hit: dict[str, Any], expected_sources: list[dict[str, Any]]) -> bool:
    meta = hit.get("metadata", {})
    src = meta.get("source_file")
    page = meta.get("page")
    return any(exp["source_file"] == src and exp["page"] == page for exp in expected_sources)


def evaluate_mode(dataset: list[dict[str, Any]], mode: str, top_k: int) -> dict[str, Any]:
    hits_at_k = 0
    hit_at_1 = 0
    reciprocal_ranks: list[float] = []
    precisions: list[float] = []
    per_question: list[dict[str, Any]] = []

    for item in dataset:
        results = hybrid_search(item["query"], top_k=top_k, mode=mode)
        first_rank = None
        relevant_in_k = 0

        for rank, res in enumerate(results, start=1):
            if _is_hit(res, item["expected_sources"]):
                relevant_in_k += 1
                if first_rank is None:
                    first_rank = rank

        hit = first_rank is not None
        if hit:
            hits_at_k += 1
        if first_rank == 1:
            hit_at_1 += 1
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
        precisions.append(relevant_in_k / len(results) if results else 0.0)

        per_question.append(
            {
                "id": item["id"],
                "hit": hit,
                "first_rank": first_rank,
                "relevant_in_k": relevant_in_k,
                "top_retrieved": [
                    f"{r['metadata'].get('source_file')}:p{r['metadata'].get('page')}"
                    for r in results[:3]
                ],
            }
        )

    total = len(dataset)
    return {
        "mode": mode,
        "top_k": top_k,
        "total_questions": total,
        "hits": hits_at_k,
        "hit_at_1": round(hit_at_1 / total, 4) if total else 0.0,
        "recall_at_k": round(hits_at_k / total, 4) if total else 0.0,
        "mrr_at_k": round(sum(reciprocal_ranks) / total, 4) if total else 0.0,
        "precision_at_k": round(sum(precisions) / total, 4) if total else 0.0,
        "details": per_question,
    }


def main() -> None:
    dataset = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    summary: list[dict[str, Any]] = []

    for k in (3, 6):
        for mode in ("dense", "bm25", "hybrid"):
            summary.append(evaluate_mode(dataset, mode=mode, top_k=k))

    EVAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n| Mode | K | Hits / Total | Hit@1 | Recall@K | MRR@K | Precision@K |")
    print("| :--- | :-: | :---: | :---: | :---: | :---: | :---: |")
    for row in summary:
        print(
            f"| {row['mode']} | {row['top_k']} | "
            f"{row['hits']}/{row['total_questions']} | "
            f"{row['hit_at_1']:.2%} | {row['recall_at_k']:.2%} | "
            f"{row['mrr_at_k']:.4f} | {row['precision_at_k']:.2%} |"
        )


if __name__ == "__main__":
    main()
