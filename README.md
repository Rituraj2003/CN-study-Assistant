# Computer Networks Hybrid RAG Assistant

A domain-specific **Computer Networks Teaching Assistant** built with **LangChain Core**, **ChromaDB**, **BM25**, **Streamlit**, and plain-Python control flow over local course PDFs and Kurose-Ross lecture slides (`.pptx`).

---

## Architecture

### 1. Offline Ingestion Pipeline (`src/ingest/`)
```text
CN PDFs & PPTX Slides
   │
   ▼
loader.py   ──▶ Ignores temp (~$) files, deduplicates by SHA-256,
   │            extracts text per page/slide (pymupdf / python-pptx),
   │            assigns coarse cn_topic metadata
   ▼
chunker.py  ──▶ RecursiveCharacterTextSplitter (850 chars, 120 overlap)
   │            assigns deterministic chunk_id ({rel_path}::p{page}::c{idx})
   ▼
index.py    ──▶ Atomic rebuild:
                1. New timestamped ChromaDB collection (local ONNX all-MiniLM-L6-v2)
                2. BM25Okapi sparse index (.tmp -> os.replace to data/bm25.pkl)
                3. Index manifest (.tmp -> os.replace to data/manifest.json)
```

### 2. Online Corrective RAG Pipeline (`src/agent/pipeline.py`)
```text
question
  │
  ▼
input_guardrail ──(prompt injection / non-CN topic)──▶ refusal ──▶ finalize_trace
  │ (valid CN query)
  ▼
for attempt in range(MAX_QUERY_RETRIES + 1):
  ├── retrieve (Hybrid Chroma + BM25, top 12 each -> RRF -> top 6)
  ├── grade_documents
  │     ├── relevant ──────────────────────▶ break -> generate_answer -> output_guardrail -> finalize_trace
  │     └── insufficient & retry left ─────▶ rewrite_query (loop once)
  └── exhausted without relevant context ──▶ no_context_fallback -> finalize_trace
```

---

## Project Structure

```text
cn-rag-app/
├── app.py                        # Clean, user-facing Streamlit chat UI
├── ingest_cli.py                 # CLI entrypoint for indexing PDFs/PPTX
├── requirements.txt              # Minimal runtime + test dependencies
├── .env.example                  # Configuration template
├── src/
│   ├── config.py                 # Paths, hyperparameters, .env loader, LLM factory (timeout/retries)
│   ├── ingest/
│   │   ├── loader.py             # File discovery, SHA-256 dedup, PDF/PPTX extraction
│   │   ├── chunker.py            # Chunking & chunk_id assignment
│   │   └── index.py              # Safe atomic indexing, cached Chroma/BM25, dense/bm25/hybrid RRF
│   ├── agent/
│   │   ├── state.py              # CNState TypedDict
│   │   ├── prompts.py            # Guardrail, Grader/Rewriter, Synthesizer prompts
│   │   ├── guardrails.py         # Injection regex, CN scope classifier, filename+page citation check
│   │   ├── nodes.py              # Pipeline step functions + per-step latency tracing
│   │   └── pipeline.py           # Plain-Python orchestrator (if/else + bounded retry loop + finally trace)
│   └── observability/
│       └── tracer.py             # Local JSONL logging (logs/traces.jsonl) & summary metrics
├── tests/                        # Pytest suite (ingestion, retrieval modes, guardrails, pipeline)
├── eval/
│   ├── cn_eval.json              # 50 ground-truth Computer Networks evaluation queries
│   ├── run_eval.py               # Reproducible Dense vs BM25 vs Hybrid benchmark
│   └── results.json              # Measured evaluation output
├── docs/
│   └── INTERVIEW_PREPARATION.md  # Deep-dive concepts, trade-offs, and interview Q&A
└── ARCHITECTURE.md               # Component-by-component system & data-flow reference
```

---

## Setup & Usage

1. **Create environment & install dependencies** (Python 3.12 recommended):
   ```bash
   cd "/Users/riturajmishra/Documents/Year2/Sem4/Computer Network/cn-rag-app"
   /opt/homebrew/bin/python3.12 -m venv .venv
   ./.venv/bin/pip install -r requirements.txt
   ```

2. **Configure `.env`**:
   ```bash
   cp .env.example .env
   ```
   Set `LLM_PROVIDER` (`gemini`, `openai`, or `groq`), `LLM_MODEL` (e.g. `gemini-3.5-flash-lite`), and your API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY`).

3. **Build the index** (PDFs only by default, or pass `--include-pptx` to include `.pptx` slides):
   ```bash
   ./.venv/bin/python ingest_cli.py --include-pptx
   ```

4. **Launch the Streamlit frontend**:
   ```bash
   ./.venv/bin/streamlit run app.py
   ```

5. **Run unit & integration tests**:
   ```bash
   ./.venv/bin/pytest -v
   ```

6. **Run retrieval evaluation**:
   ```bash
   PYTHONPATH=. ./.venv/bin/python -m eval.run_eval
   ```

7. **Inspect backend observability logs & failed queries** (developer-only):
   ```bash
   PYTHONPATH=. ./.venv/bin/python -m src.observability.tracer
   ```

---

## Measured Retrieval Benchmark (`eval/cn_eval.json`, 50 Queries)

Evaluated on the indexed 18-file corpus (`1,134` chunks across PDFs and Chapter 1–7 `.pptx` slides):

| Mode | K | Hits / Total | Hit@1 | Recall@K | MRR@K | Precision@K |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 3 | 48/50 | 72.00% | 96.00% | 0.8267 | 46.00% |
| `bm25` | 3 | 46/50 | 72.00% | 92.00% | 0.8133 | 45.33% |
| `hybrid` | 3 | 47/50 | 70.00% | 94.00% | 0.8167 | 47.33% |
| `dense` | 6 | 49/50 | 72.00% | 98.00% | 0.8300 | 29.33% |
| `bm25` | 6 | 48/50 | 72.00% | 96.00% | 0.8233 | 30.00% |
| `hybrid` | 6 | 50/50 | 70.00% | 100.00% | 0.8383 | 31.33% |

---

## Known Limitations

- **No OCR**: Scanned/image-only pages yield empty text and are skipped (`15` pages skipped in the current corpus).
- **Chapter 3 overlap**: Both `chapter3.pdf` and `Chapter_3_v8.2.pptx` are indexed, so duplicate Chapter 3 slides can appear across different file names.
- **Citation check scope**: `verify_output_grounding()` validates `[filename, p. X]` pairs against retrieved metadata; it does **not** perform semantic claim-level entailment.
- **Basic guardrails**: Regex injection checks and LLM classifiers are best-effort filters, not hard security boundaries.
