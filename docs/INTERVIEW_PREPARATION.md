# Interview Preparation Guide — Computer Networks Hybrid RAG Assistant

This guide is grounded strictly in the actual code, architecture, and measured evaluation results of `cn-rag-app`.

---

## 1. 60-Second Project Pitch

> "I built a domain-specific **Computer Networks Teaching Assistant** using **Hybrid RAG** and **LangChain Core** over my university PDFs and Kurose-Ross lecture slides. Offline, it deduplicates files with SHA-256, chunks pages into 850-character segments, and indexes them into both **ChromaDB** (local `all-MiniLM-L6-v2` embeddings) and **BM25** using atomic rebuilds. Online, a lightweight Python pipeline (`pipeline.py`) runs an input guardrail, fuses top-12 dense and top-12 BM25 candidates via **Reciprocal Rank Fusion (RRF)** into 6 chunks, grades relevance with a max-1 query rewrite loop, and validates `[filename, p. X]` citations against retrieved metadata. On a 50-question CN evaluation set, Hybrid RRF@6 achieved **100% Recall@6** and **0.8383 MRR@6**, outperforming Dense-only (98.00% Recall, 0.8300 MRR) and BM25-only (96.00% Recall, 0.8233 MRR)."

---

## 2. End-to-End Data Flow

### Offline Ingestion (`src/ingest/`)
1. **Discovery & Deduplication (`loader.py`)**: `load_cn_documents()` walks the parent `Computer Network/` folder, skips `cn-rag-app/` and `~$*` lock files, hashes each file with SHA-256 (`lab/cn19.pdf` is skipped as an exact duplicate of `cn19.pdf`), extracts page/slide text via `pymupdf` / `python-pptx`, and tags each document with a heuristic `cn_topic`.
2. **Chunking (`chunker.py`)**: `chunk_documents()` uses `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=850`, `CHUNK_OVERLAP=120`) and assigns `{rel_path}::p{page}::c{idx}` as `chunk_id`.
3. **Atomic Indexing (`index.py`)**: `build_index()` aborts if `chunks` is empty, creates a new timestamped Chroma collection (`cn_documents_<ms>`), adds batches of 100 chunks, writes `bm25.pkl` and `manifest.json` via `.tmp` + `os.replace()`, deletes old collections only after cutover, and clears the in-memory cache.

### Online Query Execution (`src/agent/pipeline.py` & `nodes.py`)
1. `input_guardrail_node`: Runs regex injection detection (`detect_prompt_injection`) followed by structured LLM classification (`InputGuardrailResult`: `is_safe`, `is_cn_related`, `intent`). If unsafe or off-topic, runs `refusal_node` and exits cleanly.
2. **Bounded Retrieval + Grading Loop** (`for attempt in range(MAX_QUERY_RETRIES + 1)`):
   - `retrieve_node`: Calls `hybrid_search(query, top_k=6, mode="hybrid")` using cached Chroma client + mtime-cached BM25 bundle.
   - `grade_documents_node`: Calls `GradeAndRewriteResult` structured output to keep only relevant chunk IDs or propose an expanded CN `rewritten_query`.
   - If relevant, exits the loop; if insufficient and `attempt < MAX_QUERY_RETRIES` (`1`), runs `rewrite_query_node` and retries once.
3. `no_context_fallback_node`: Runs if no relevant chunks are found after the retry; for verified CN questions (`is_cn_related=True`), uses `GENERAL_CN_FALLBACK_SYSTEM` to provide a clearly labeled standard-CN explanation (`status="answered_general_cn"`, zero fake citations).
4. `generate_answer_node`: Formats context inside `<context><doc ...>...</doc></context>` tags and generates Markdown answers tailored to `intent` (tables for comparisons, formula → substitution → units for calculations).
5. `output_guardrail_node`: Calls `verify_output_grounding()` to verify `[filename, p. X]` pairs against retrieved metadata.
6. `finalize_trace_node` (inside `finally:`): Silently logs full backend observability data to `logs/traces.jsonl`—including `question`, `guardrail_reason`, `retrieved_chunks` (with ranks, RRF scores, and `text_preview`), `relevant_chunks`, the exact `answer` shown to the user, `citations`, `grounding_ok`, latency, and `error`—while keeping the Streamlit frontend (`app.py`) strictly clean and user-facing. Inspect backend metrics anytime with `PYTHONPATH=. ./.venv/bin/python -m src.observability.tracer`.

---

## 3. Core Technical Concepts & Why We Chose Them

| Component | Choice Made | Why It Works for CN | Alternative & Trade-off |
| :--- | :--- | :--- | :--- |
| **Dense Retrieval** | ChromaDB + local ONNX `all-MiniLM-L6-v2` | Captures semantic paraphrases (*"avoid overwhelming receiver"* → flow control) at \$0 API cost. | Cloud embeddings (higher accuracy on long prose, but costs money and adds network dependency). |
| **Sparse Retrieval** | `BM25Okapi` with custom `_tokenize()` (`[a-z0-9_./-]+`) | Preserves exact CN tokens (`802.11`, `csma/cd`, `RFC 3439`, `SYN-ACK`) that dense vectors blur. | Default whitespace/alphanumeric splitting breaks `802.11` or `csma/cd`. |
| **Rank Fusion** | **RRF** ($\sum \frac{1}{60 + \text{rank}}$) | Combines incompatible score scales (cosine distance vs unbounded BM25) without score normalization tuning. | Weighted linear combination $\alpha \cdot \text{dense} + (1-\alpha)\cdot \text{bm25}$ requires calibrating min-max bounds. |
| **Chunking** | `850` chars, `120` overlap | Fits ~1 slide or ~1–2 PDF paragraphs cleanly without diluting embeddings; overlap preserves sentence continuity. | Larger chunks (`2000+`) reduce precision; smaller (`200`) lose context. |
| **Retrieval Counts** | `candidate_k = 12` each → `top_k = 6` fused | Gives RRF enough overlap candidates while keeping prompt tokens and grader latency low. | Sending 20+ chunks increases LLM cost, latency, and "lost in the middle" distraction. |
| **Orchestration** | Plain Python (`if/else` + `for` + `try/finally`) + `langchain-core` | Every line of control flow is visible top-to-bottom in `pipeline.py`, zero graph-framework overhead. | Graph frameworks (`LangGraph`) help when you need persistence, human-in-the-loop interrupts, or multi-agent routing—none needed here. |

---

## 4. Actual Evaluation Results (`eval/run_eval.py`)

Evaluated across `50` verified ground-truth CN queries in `eval/cn_eval.json` (`1,134` chunks indexed across 18 files):

| Mode | K | Hits / Total | Hit@1 | Recall@K | MRR@K | Precision@K |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 3 | 48/50 | 72.00% | 96.00% | 0.8267 | 46.00% |
| `bm25` | 3 | 46/50 | 72.00% | 92.00% | 0.8133 | 45.33% |
| `hybrid` | 3 | 47/50 | 70.00% | 94.00% | 0.8167 | 47.33% |
| `dense` | 6 | 49/50 | 72.00% | 98.00% | 0.8300 | 29.33% |
| `bm25` | 6 | 48/50 | 72.00% | 96.00% | 0.8233 | 30.00% |
| `hybrid` | 6 | 50/50 | 70.00% | 100.00% | 0.8383 | 31.33% |

### Key Analytical Takeaways from Our Measurements
- **Why Hybrid@6 outperformed both individual retrievers**:
  - `dense@6` missed `q04_gobackn_vs_sr` (`49/50`, `98.00%` Recall@6), matching earlier pipelining/RDT slides instead of the specific Go-Back-N vs. Selective Repeat comparison slides.
  - `bm25@6` missed `q12_80211_rts_cts` and `q34_bluetooth_polling` (`48/50`, `96.00%` Recall@6) due to vocabulary mismatch between the query wording and slide text.
  - `hybrid@6` combined both strengths and achieved **`50/50` (`100.00%` Recall@6)** plus the highest **MRR@6 (`0.8383`)** and **Precision@6 (`31.33%`)**.
- **Why `top_k=6` instead of `3`**: At `K=3`, `hybrid@3` got `94.00%` Recall@3 (and top Precision@3 of `47.33%`) while `dense@3` got `96.00%`. Passing `top_k=6` to `grade_documents_node` captures `100%` of relevant targets while letting the LLM grader filter noise.

---

## 5. Honest Limitations & Trade-Offs

1. **No OCR**: `pymupdf` extracts embedded text only; `15` near-empty/image pages were skipped during indexing.
2. **Same-chapter cross-format duplication**: Both `chapter3.pdf` and `Chapter_3_v8.2.pptx` exist with different file formats, so SHA-256 deduplication does not collapse them; both can occupy top-K slots for Chapter 3 queries.
3. **Per-page chunking**: Splitting inside each page independently means long multi-page topics do not overlap across page boundaries, and a second chunk on a slide may lose its slide title.
4. **BM25 on tiny corpora**: During unit testing we observed that on a 2-document corpus, `BM25Okapi` IDF ($\log\frac{N - df + 0.5}{df + 0.5}$) evaluates to `0` when $N=2, df=1$. It works well at real corpus scale ($N=1,085$).
5. **Citation validation is syntactic, not semantic**: `verify_output_grounding()` checks that `[filename, p. X]` pairs came from retrieved chunks, **not** whether the claim in that sentence is semantically entailed by that page.
6. **Guardrails are best-effort**: Regex injection checks are easy to paraphrase around, LLM classifiers can misclassify edge questions, and `<context>` XML tags do not physically isolate instructions from data.

---

## 6. Frequently Asked Interview Questions & Strong Answers

**Q1: Why did you use Hybrid Search (Chroma + BM25) instead of just a vector database?**
- *Answer*: Vector embeddings capture semantic meaning (like `"how does 802.11 avoid wireless collisions"` and `"Bluetooth polling drawbacks"`, where `bm25@6` missed 2 questions), while BM25 catches exact protocol comparisons/terms (like `Go-Back-N vs Selective Repeat`, where `dense@6` missed `q04`). Combining them via RRF lifted Recall@6 to `100%` (`50/50`) and improved MRR@6 to `0.8383` and Precision@6 to `31.33%` on our 50-question benchmark.

**Q2: Explain Reciprocal Rank Fusion (RRF) and why you chose $k=60$.**
- *Answer*: Cosine distances and BM25 scores live on completely different numerical scales. RRF avoids fragile score normalization by fusing *ranks* instead: $\text{score}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$. Using $k=60$ prevents rank-1 from dominating rank-2 too aggressively while still rewarding documents that appear high in *both* lists.

**Q3: Why did you use plain Python control flow instead of an agent orchestration framework like LangGraph?**
- *Answer*: I audited the workflow and saw we only had one scope check and a bounded 1-retry loop (`MAX_QUERY_RETRIES = 1`) with no checkpointing, human-in-the-loop pauses, or multi-agent routing. Replacing a graph framework with a 40-line `if/else` + `for` + `try/finally` function in `pipeline.py` removed a dependency, unified error/success trace logging, and made every line easy to debug and explain.

**Q4: How do you prevent your vector index from breaking if an ingestion rebuild fails halfway?**
- *Answer*: In `build_index()`, we fail fast if zero chunks are extracted, write new embeddings into a fresh timestamped Chroma collection (`cn_documents_<ms>`), write `bm25.pkl` and `manifest.json` using `.tmp` files + atomic `os.replace()`, and only delete the previous Chroma collection *after* the new manifest cutover succeeds.

**Q5: How do you prevent hallucinations, and where can your current check still fail?**
- *Answer*: Three layers: (1) `grade_documents_node` drops irrelevant chunks and forces `no_context_fallback_node` when nothing relevant remains; (2) the synthesizer prompt restricts answers to `<context>`; (3) `verify_output_grounding()` parses inline `[filename, p. X]` citations and flags any pair not present in `relevant_docs`. Limitation: this verifies *source attribution*, not *claim-level entailment*—an LLM could still misinterpret a formula from a valid page.

**Q6: Why didn't you add a cross-encoder reranker, OCR, or multi-agent system?**
- *Answer*: Avoiding over-engineering. Hybrid RRF@6 already hit `50/50` (`100%` Recall@6, `0.8383` MRR@6) on our 50-question dataset, and `grade_documents_node` acts as an LLM relevance filter over the 6 candidates. Adding a cross-encoder or multi-agent swarm would add latency and dependencies without solving a measured bottleneck first.
