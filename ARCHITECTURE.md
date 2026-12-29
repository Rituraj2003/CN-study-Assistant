# System Architecture — Computer Networks Hybrid RAG Assistant

This document describes the exact implemented architecture of `cn-rag-app`, grounded in the current Python + `langchain-core` codebase.

---

## 1. High-Level System Overview

The system is split into two decoupled pipelines sharing local storage (`data/` and `logs/`):

```text
+-------------------------------------------------------------------------+
|                    OFFLINE INGESTION PIPELINE                           |
|                                                                         |
|  CN Folder (PDFs & .pptx)                                               |
|     │                                                                   |
|     ▼                                                                   |
|  src/ingest/loader.py   ──▶ Skip ~$, .git, cn-rag-app; SHA-256 dedup;  |
|     │                       PyMuPDF / python-pptx text + topic tags     |
|     ▼                                                                   |
|  src/ingest/chunker.py  ──▶ RecursiveCharacterTextSplitter (850 / 120)  |
|     │                       chunk_id = "{rel_path}::p{page}::c{idx}"    |
|     ▼                                                                   |
|  src/ingest/index.py    ──▶ Atomic Rebuild:                             |
|                             1. ChromaDB collection (ONNX MiniLM-L6-v2)  |
|                             2. BM25Okapi (.tmp -> os.replace bm25.pkl)  |
|                             3. Manifest (.tmp -> os.replace manifest)   |
+-------------------------------------------------------------------------+
                                    │
                       persisted in data/ & cached
                                    │
                                    ▼
+-------------------------------------------------------------------------+
|                    ONLINE QUERY PIPELINE (pipeline.py)                  |
|                                                                         |
|  User Query (Streamlit app.py)                                          |
|     │                                                                   |
|     ▼                                                                   |
|  1. input_guardrail_node  ──(injection / off-topic)──▶ refusal_node     |
|     │ (valid CN query)                                     │            |
|     ▼                                                      │            |
|  2. Bounded Retry Loop (max 1 rewrite):                    │            |
|     ├── retrieve_node (Dense top-12 + BM25 top-12 -> RRF top-6)        |
|     └── grade_documents_node                               │            |
|           ├── relevant ──▶ break                           │            |
|           └── insufficient (attempt == 0)                  │            |
|                 ──▶ rewrite_query_node ──▶ retry retrieve  │            |
|     │                                                      │            |
|     ├──(still insufficient)──▶ no_context_fallback_node ───┼────┐       |
|     │                          (labeled general CN answer) │    │       |
|     ▼                                                      │    │       |
|  3. generate_answer_node (<context> isolation + intent fmt)│    │       |
|     │                                                      │    │       |
|     ▼                                                      │    │       |
|  4. output_guardrail_node ([filename, p. X] validation)    │    │       |
|     │                                                      ▼    ▼       |
|     └─────────────────────────────────────────▶ finally: finalize_trace |
|                                                        │                |
|                                                        ▼                |
|                                                  logs/traces.jsonl      |
+-------------------------------------------------------------------------+
```

---

## 2. Component-by-Component Design

### A. Configuration & LLM Factory (`src/config.py`)
- **Paths**: Resolves `APP_DIR`, `CN_DOCS_DIR` (parent `Computer Network/` folder), `DATA_DIR` (`data/chroma`, `data/bm25.pkl`, `data/manifest.json`), and `LOGS_DIR` (`logs/traces.jsonl`).
- **Dynamic `.env` Loading**: `load_settings()` calls `load_dotenv(..., override=True)` so `.env` edits take effect without restarting the Streamlit process.
- **Multi-Provider Factory (`get_llm`)**: Instantiates `ChatGoogleGenerativeAI`, `ChatOpenAI`, or `ChatGroq` (`langchain-core` `BaseChatModel` implementations) with `LLM_TIMEOUT_SECONDS = 30.0` and `LLM_MAX_RETRIES = 2`.

### B. Document Ingestion & Hybrid Indexing (`src/ingest/`)
1. **`loader.py` (`load_cn_documents`)**
   - Recursively finds `.pdf` (and `.pptx` when `include_pptx=True`), skipping `cn-rag-app/`, `.venv/`, `.git/`, `__pycache__/`, and temp files (`~$*`, `.*`).
   - Computes **SHA-256** file hashes to skip byte-identical duplicates (currently skips `lab/cn19.pdf` as a duplicate of `cn19.pdf`).
   - Extracts text per page/slide (`pymupdf` `get_text("text", sort=True)`, `python-pptx` shapes + tables + notes), skips near-empty pages (`< 25` chars PDF / `< 20` chars PPTX), and assigns a heuristic `cn_topic` (`Application Layer`, `Transport Layer`, `Network Layer`, `Link Layer`, `Lab & IPC`, or `General CN`).
2. **`chunker.py` (`chunk_documents`)**
   - Splits extracted `Document` objects using `RecursiveCharacterTextSplitter(chunk_size=850, chunk_overlap=120)`.
   - Assigns deterministic `chunk_id` metadata: `{rel_path}::p{page}::c{idx}`.
3. **`index.py` (`build_index`, `hybrid_search`)**
   - **Safe Rebuild**: Aborts before touching existing data if `chunks` is empty; embeds into a new timestamped Chroma collection (`cn_documents_<ms>`); writes `bm25.pkl` and `manifest.json` atomically via `.tmp` + `os.replace()`; deletes old Chroma collections only after cutover succeeds.
   - **Resource Caching**: Reuses the `chromadb.PersistentClient` + `DefaultEmbeddingFunction()` (`all-MiniLM-L6-v2` ONNX) and caches `bm25.pkl` in memory keyed by file path + `st_mtime`.
   - **Hybrid Retrieval + RRF**:
     - Dense: Chroma cosine query (`candidate_k = 12`).
     - Sparse: `BM25Okapi` with regex `_tokenize()` (`[a-z0-9_./-]+`) preserving protocol identifiers like `802.11`, `csma/cd`, and `syn-ack` (`candidate_k = 12`).
     - Fusion: $\text{RRF}(d) = \sum_{r \in \{\text{vector}, \text{bm25}\}} \frac{1}{60 + \text{rank}_r(d)}$, returning top `6` (`RETRIEVAL_TOP_K = 6`) with `vector_rank`, `vector_distance`, `bm25_rank`, `bm25_score`, `rrf_score`, and `matched_by`.
     - Supports `mode="dense" | "bm25" | "hybrid"` for ablation and evaluation.

### C. Query Pipeline, Guardrails & Prompts (`src/agent/`)
- **State (`state.py`)**: `CNState` `TypedDict` carries `question`, `active_query`, guardrail fields (`is_cn_related`, `is_safe`, `intent`, `guardrail_reason`), retrieval fields (`retrieved_docs`, `relevant_docs`, `relevance_status`, `retry_count`), output fields (`answer`, `citations`, `grounding_ok`, `status`), and observability fields (`error`, `trace_steps`, `started_at`).
- **Orchestrator (`pipeline.py`)**: `run_cn_agent(question)` executes step functions sequentially in plain Python (`if/else` + `for` loop with `MAX_QUERY_RETRIES = 1` + `try/except/finally`).
- **Guardrails (`guardrails.py`)**:
  - `detect_prompt_injection()`: Fast regex check for common rule-override patterns.
  - `classify_query_with_llm()`: Structured Pydantic classifier (`InputGuardrailResult`) enforcing Computer Networks scope.
  - `verify_output_grounding()`: Extracts inline `[filename, p. X]` citations and checks `(source_file, page)` pairs against `relevant_docs` metadata (flagging unverified pages or appending verified `**Sources**` when omitted).
- **Prompts (`prompts.py`)**: Dedicated system prompts for classification, retrieval grading/rewriting (`GradeAndRewriteResult`), and `<context><doc ...>...</doc></context>` synthesis with intent-specific formatting (tables for comparisons, formula → substitution → units for numericals).

### D. Frontend & Backend-Only Observability (`app.py`, `src/observability/tracer.py`)
- **`app.py`**: Clean, user-facing Streamlit chat interface showing only CN answers, inline `[filename, p. X]` citations, sample CN questions, and a Clear Conversation button (no internal paths, API status, index buttons, retrieval scores, or pipeline traces exposed to end users).
- **`tracer.py` (Backend Only)**: Silently appends one JSON record per run to `logs/traces.jsonl` capturing the user's `question`, `active_query`, `guardrail_reason`, `retrieved_chunks` (including `source_file`, `page`, ranks, RRF scores, and `text_preview`), `relevant_chunks`, final `answer`, `citations`, `grounding_ok`, `status`, `error`, `total_ms`, and per-step timings—never API keys. Run `PYTHONPATH=. ./.venv/bin/python -m src.observability.tracer` in the terminal to inspect aggregate metrics and failing/retried queries.

---

## 3. Current Corpus & Evaluation Snapshot

- **Indexed Corpus (`data/manifest.json`)**: `18` unique files (`20` found, `2` duplicates skipped), `1,013` pages/slides, `1,134` chunks, `29` empty pages skipped.
- **Automated Tests (`tests/`)**: `11` deterministic `pytest` tests covering ingestion/dedup, safe rebuilds, retrieval modes, prompt injection, `[filename, p. X]` citation checks, 1-retry rewrite flow, out-of-domain refusal, general-CN fallback, error trace logging, and tracer summary metrics.
- **Retrieval Benchmark (`eval/run_eval.py`, 50 queries)**:
  - `dense@6`: `49/50` (`98.00%` Recall@6, `0.8300` MRR@6, `72.00%` Hit@1)
  - `bm25@6`: `48/50` (`96.00%` Recall@6, `0.8233` MRR@6, `72.00%` Hit@1)
  - `hybrid@6`: **`50/50` (`100.00%` Recall@6, `0.8383` MRR@6, `31.33%` Precision@6)**
