# ATLAS repository audit

Audit date: 2026-11-27
Repository baseline: `main` at `36d91eb` (`Initial Atlas RAG chatbot release`), clean before this work.

## Baseline checks

| Check | Result |
|---|---|
| Ground-truth verifier | Passed: 50 cases (40 answerable, 10 out of scope) |
| Non-UI automated suite | Passed: 100 tests in 36.95 seconds, with one ChromaDB deprecation warning |
| Streamlit `AppTest` pages | Did not complete: the first existing page render stalled beyond 180 seconds; a standalone render also remained blocked beyond 60 seconds and was interrupted |
| Benchmark artifacts | Existing retrieval and Gemini reports dated 2026-11-25; these were inspected, not rerun during the audit |

The UI result is an environment-level baseline limitation observed before code changes. The full 109-test command did not complete because it stalled on its first `AppTest` render. The non-UI 100-test suite includes chunking, embeddings, Chroma indexing, hybrid retrieval, chatbot, citation/refusal, and evaluation checks.

## Existing benchmark record

The saved benchmark reports use 454 source documents and the `recursive-150-30-hdr` chunk configuration. Retrieval results use the 50-question ground-truth set with three repeats (150 timed queries).

| MiniLM hybrid + location retrieval | Saved result |
|---|---:|
| Recall@3 | 0.975 |
| MRR | 0.908 |
| nDCG@5 | 0.926 |
| Retrieved-context fact coverage | 1.000 |
| Warm latency, median / P95 | 13.45 / 17.64 ms |

The saved Gemini answer evaluation uses `gemini-3.5-flash-lite` and reports fact recall 0.925, all-facts-correct 0.925, citations to a relevant document 0.925, correct refusals for the 10 out-of-scope questions 1.000, invalid citations 0, and unsupported-number answers 0. These are historical, small-dataset measurements; this audit did not call Gemini or reproduce those measurements.

## Repository map and reusable parts

| Area | Existing implementation | Reuse decision |
|---|---|---|
| Ingestion | `scraper.py` normalizes a Wikipedia population table, fetches MediaWiki extracts with retries, and writes CSV/JSONL documents | Preserve this data format and scraper; add source adapters alongside it |
| Chunking | `src/chunking.py` supports fixed, sentence-aware, and recursive spans, title headers, and coverage statistics | Keep the chunk contract and extend metadata for other source types |
| Embeddings | `src/embeddings.py` has a MiniLM baseline, E5/BGE options, and an offline hashing embedder | Preserve model-specific prefixes; the new provider protocol keeps implementations replaceable |
| Indexing | `src/indexing.py` writes persistent Chroma collections and manifests; `build_index.py` backs up before rebuild | Keep Chroma initially and retain manifest compatibility |
| Retrieval | `src/retrieval.py` combines Chroma dense search, in-process BM25, RRF, location linking, follow-up resolution, and a bounded query cache | Retain the ranking path; add collection and metadata filters in the multi-source phase |
| Generation | `src/llm.py` builds grounded prompts, retries Gemini calls, and falls back on configured model 404s; `chatbot.py` checks citations and refusals | Keep Gemini as the default and make provider contracts explicit |
| Evaluation | `src/evaluation.py`, `src/benchmarking.py`, and `src/reporting.py` calculate retrieval, refusal, latency, and rule-based answer metrics | Preserve the 50-case ground truth and saved reports; add suites per new module |
| UI | `app.py`, `app_pages/`, and `atlas_ui.py` provide Chat, Data Explorer, Analytics, RAG Performance, and About pages | Keep Streamlit and current pages; add new workflows incrementally |
| Runtime | `run_atlas.bat`, `.env.example`, and `requirements.txt` cover the Windows launcher and dependencies | Preserve the launcher; avoid a new dependency until a slice requires it |

## Remaining architectural limitations and technical debt

- Chroma has one fixed Wikipedia collection. Retrieval loads its chunk text and metadata into memory to build BM25, and it has no collection selection or general metadata-filter API yet.
- The JSONL source schema is Wikipedia-oriented. There is no upload parsing, extracted text store, file validation, OCR, or document lifecycle.
- Gemini is the only production text-generation provider. The new provider protocol supports later adapters, but no provider selection or second production adapter exists.
- Typed embedding, generation, vector-collection, and metadata interfaces now exist. The current application still uses MiniLM, Chroma, and Gemini directly; collection filtering and metadata-driven retrieval are not wired in yet.
- SQLite now stores owner-scoped collections, source metadata, and explicitly recorded interaction events. The store is not yet connected to ingestion, retrieval, or the UI, and therefore does not provide user authentication or application-level permission enforcement.
- The app is local and single-user today. Streamlit session state holds chat state; it is not a durable or authenticated user history. The storage API can clear recorded events for an owner, but no UI controls or automatic history recording exist.
- No agent orchestrator, multimodal processors, recommendation service, isolated data-analysis runner, Docker setup, or automated CI workflow exists.
- `scraper.py` creates the data directory at import time and performs live network work only when its CLI is run. Document parsers should be pure and side-effect free at import time.
- The saved answer checks are rule-based and the manual review CSV is still necessary; the benchmark does not establish general answer faithfulness.

## Target architecture

```mermaid
flowchart LR
  UI[Streamlit pages] --> SVC[Application services]
  SVC --> RET[Knowledge retrieval]
  SVC --> ING[Ingestion and document processing]
  SVC --> AG[Bounded agent orchestration]
  SVC --> REC[Recommendations and analytics]
  SVC --> DA[Data Analysis Agent]
  ING --> DOC[Document storage]
  ING --> VEC[Chroma vector collections]
  RET --> VEC
  AG --> RET
  DA --> RET
  DA --> PY[Pandas and NumPy tools]
  RET --> META[MetadataStore interface]
  ING --> META
  AG --> META
  REC --> META
  META --> SQL[SQLite metadata and interaction store]
  SVC --> LLM[Text / vision / audio provider interfaces]
  LLM --> GEM[Gemini adapter]
  LLM --> LOCAL[Optional local model adapters]
```

Keep the current Wikipedia index and answer route as the first data source. SQLite owns collection and source metadata, while Chroma continues to own vectors and chunk text. Parsed source content will be stored separately with stable source IDs and checksums. Services receive protocols for embeddings, text generation, vector collections, and metadata; the UI remains a caller of those services rather than a place for ingestion or retrieval logic.

`owner_id` is required by the metadata API and is part of the database constraints. The current local UI has no authentication, so the owner identifier must come from a trusted identity provider before multi-user deployment; the storage API alone is not an authentication system.

## Post-audit implementation update (2026-11-28)

The baseline above remains the untouched Wikipedia RAG reference. The document-intelligence slice adds validated TXT, Markdown, CSV, PDF, DOCX, XLSX, and raster-image extraction; separate uploaded-document and vector storage; owner-scoped collection metadata; a Streamlit Knowledge Library; collection and selected-document retrieval; and owner-confirmed deletion across Chroma, SQLite, and local file storage. Local Tesseract OCR can index image text and scanned PDF pages in the same collection pipeline. Multimodal Studio sends images to configured Gemini Vision through the shared supervisor, optionally performs collection- and document-filtered hybrid retrieval, and can produce a citation-checked report with visible agent steps. Audio Studio routes bounded WAV recordings through the shared supervisor, supports transcript-grounded tasks and optional collection retrieval, shows a trace, and retains the existing local transcript indexing path. Research Workspace coordinates the existing Wikipedia and collection hybrid retrievers through working RAG, Research, and Report agents; it records visible bounded steps, verifies citations, and offers opt-in metadata-only history. `run_document_evaluation.py` compares dense, BM25, and hybrid retrieval over a checked-in synthetic fixture and records Recall@K, Precision@K, NDCG@K, MRR, latency, and dataset hash. The generated fixture report is deliberately labeled as a smoke result, not a representative benchmark.

At the earlier agent-integration checkpoint, the non-UI suite passed **140 tests** with one Chroma deprecation warning; the 50-case Wikipedia verifier passed, `pip check` found no broken requirements, and 58 Python files compiled. The Streamlit agent API loaded Research Workspace with status `ready` using isolated temporary storage; the page exposes source selection and opt-in trace storage. The Audio Studio readiness check also passed with its bounded WAV uploader. No research request, audio submission, or Gemini call was made. Tesseract's executable is absent from this environment, so OCR behavior is covered with a mock engine and real pypdfium2 PDF rendering; the default missing-engine capability message was also checked. The earlier AppTest hang remains an environment limitation. Authentication, hard task cancellation, re-index controls, video processing, and format-specific quality datasets remain open.

The Data Analysis Lab slice added bounded CSV/XLSX loading, session-local profiling and Plotly views, and deterministic fixed-operation question routing. The shared `AtlasTaskSupervisor` routes explicit dataset tasks to `DataAnalysisAgent` and preserves the existing source-based RAG/Research path. Optional selected knowledge sources now use the same owner-scoped hybrid retrieval tools; the report can cite both the deterministic dataset result and retrieved passages. Data values in prompts remain untrusted evidence, and no arbitrary generated code runs. `run_agent_evaluation.py` records routing, execution, step-count, model-call, and latency metrics on five synthetic cases; its latest run measured 1.00 task/tool/execution rates, 2 mean steps, zero model calls, and 0.07 ms mean / 0.12 ms P95 route latency. These are small fixture pipeline measurements, not analytical quality results. Focused tests cover CSV/XLSX handling, profile metrics, formula behavior, question intents, limits, infinite values, supervisor routing, privacy-safe traces, combined citations, and real collection retrieval. Phase verification: 165 non-UI tests pass with one ChromaDB deprecation warning; the Wikipedia verifier, `pip check`, Python compilation, and `git diff --check` pass, and the Streamlit agent API reports Data Analysis Lab and Research Workspace ready with isolated storage. Prediction, time-series forecasting, data mutation/cleaning, persistent dataset storage, and multimodal/recommendation agent integration remain unimplemented.

The local deployment slice adds a loopback-only Docker Compose service with persistent data/model-cache volumes, a non-root runtime, read-only container filesystem, explicit compute/PID limits, and conditional first-run Wikipedia index creation. `.dockerignore` excludes secrets, local indexes, metadata, and uploaded originals. Docker Compose configuration validation passes; the Linux engine was unavailable, so the image was not built or started. The container remains a single-user local option, not a public deployment target, because the app has no authentication.

The current Audio Agent integration uses BM25 over question-ranked transcript chunks, optional owner-scoped collection retrieval, and the shared citation-checking report agent. `run_audio_evaluation.py` records a synthetic passage-retrieval smoke report; it does not measure transcription or answer quality. The current full non-UI suite passes **182 tests** with one ChromaDB deprecation warning, and the Wikipedia verifier, `pip check`, compilation, and diff checks pass. No live Gemini call was made. An isolated Streamlit server did not open its listener in this environment, so the audio page has not been visually verified here.
