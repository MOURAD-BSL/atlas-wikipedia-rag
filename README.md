# ATLAS — Agentic, Multimodal Knowledge & Intelligence Platform

ATLAS is being extended from its Wikipedia-grounded RAG assistant into a modular knowledge and intelligence platform. The current working product remains the Streamlit RAG application: it searches the supplied Wikipedia population corpus, combines dense and BM25 retrieval with Reciprocal Rank Fusion, and uses Gemini for cited answers. If evidence is insufficient, Atlas refuses; without a Gemini API key, retrieval and source viewing still work.

The repository audit and phased architecture are documented in [docs/audit.md](docs/audit.md) and [docs/implementation-plan.md](docs/implementation-plan.md). New platform capabilities are being added behind service boundaries while the existing RAG path remains compatible.

## Features

- Streamlit chat with conversation history and visible retrieval/generation stages.
- CSV and JSONL ingestion, text cleanup, configurable chunking, MiniLM embeddings, and a persistent Chroma index.
- Dense semantic search, BM25 keyword search, and Reciprocal Rank Fusion with country/location linking.
- Gemini answers grounded in retrieved excerpts, with citations and an evidence-based refusal gate.
- When a chat question is outside the indexed Wikipedia data, ATLAS explains the limit and offers clickable questions about supported country facts, capitals, borders, and population figures.
- Benchmark pages and saved results for chunking, retrieval, latency, refusal calibration, and Gemini answer evaluation.
- Windows launcher that checks Python and dependencies, prepares a virtual environment, builds a missing index, and opens the app.
- Knowledge Library: upload PDF, DOCX, XLSX, CSV, TXT, Markdown, and OCR-enabled raster image files into owner-scoped collections, then search a full collection or selected documents with hybrid retrieval and source citations.
- Separate SQLite metadata and Chroma document indexes keep uploaded collections isolated from the Wikipedia index and its rebuild/backup process.
- Document upload validation, ingestion status, owner-confirmed source deletion, evidence passages, and retrieval-only mode when Gemini is not configured.
- Local Tesseract OCR can extract text from images and scanned PDF pages and index the result through the same collection retrieval pipeline.
- Multimodal Studio sends validated images to Gemini Vision through the shared task supervisor, optionally searches one selected collection and document subset with hybrid retrieval, and produces a cited report with a visible agent trace when Gemini reporting is configured.
- Audio Studio uses the shared supervisor for bounded WAV transcription, BM25-ranked transcript questions, optional cited knowledge search, and local transcript indexing.
- Video Studio extracts a bounded sample of local key frames, sends them with a Gemini video input for analysis/transcription, shows timestamped previews, and connects the result to optional collection retrieval and indexing.
- Research Workspace routes selected Wikipedia and document-collection sources through real hybrid-search tools, then checks citations on a single grounded report.
- AI Recommendations ranks documents in selected knowledge collections from explicit interest topics and gives an explanation for each match.
- Data Analysis Lab profiles and visualizes bounded CSV/XLSX datasets with fixed local Pandas operations; uploads are session-only and are not sent to a model.

## Quick start on Windows

1. Install Python 3.11 or newer and make sure `py -3` or `python` works in a terminal.
2. Copy `.env.example` to `.env` and add your Gemini key to `GEMINI_API_KEY`.
3. Double-click `run_atlas.bat` and keep its terminal open while you use the app.

The launcher installs missing packages into `.venv`, creates `.env` from the example if it is missing, builds the index if needed, and starts Streamlit. The first run needs internet access for package/model downloads. If the API key is missing or invalid, the terminal and app explain the issue; never put a real key in a source file or public issue.

## Manual setup and launch

Open PowerShell in the project folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY
python build_index.py
python -m streamlit run app.py --server.headless false
```

Open <http://localhost:8501> if the browser does not open automatically. To rebuild the index after changing the data or chunk settings, run:

```powershell
python build_index.py --rebuild
```

The old index is backed up before a rebuild.

## Run locally with Docker Desktop

The optional Compose setup is for one local user. It binds only to `127.0.0.1:8501`, persists ATLAS data and the Hugging Face model cache in named volumes, runs as a non-root user with a read-only container filesystem, and builds the Wikipedia index in its data volume only when that volume has no manifest. It installs English Tesseract OCR. The image is large because it includes PyTorch and Sentence Transformers; the first build and first MiniLM download need internet access.

In PowerShell, create `.env` from `.env.example` once if you do not already have a private `.env`, then run:

```powershell
docker compose up --build
```

Open <http://localhost:8501>. The default `ATLAS_CONTAINER_MEMORY` and `ATLAS_CONTAINER_CPUS` values are in `.env.example` and can be adjusted for the machine. `docker compose down` stops the app and keeps its volumes. The container has no sign-in, so this loopback-only setup is not suitable for public or shared deployment. The Docker image build was not run in the current environment because Docker Desktop's Linux engine is unavailable; `docker compose config --quiet` validates the Compose configuration.

## Knowledge Library

Open **Knowledge Library** in the navigation, create a collection, and upload up to 20 MB per file. Atlas extracts text or local OCR output, records its checksum and source metadata in SQLite, stores the original under `data/knowledge_documents/`, and indexes chunks in a separate Chroma database under `data/knowledge_vectors/`. The existing recursive chunker, configured embedding model, dense Chroma search, BM25, and reciprocal-rank fusion are reused. Collection questions can search the full collection or intersect selected documents with source-type metadata filters. Answers use the configured Gemini provider and return passages that support their citations. Without a Gemini key, the page still exposes retrieved evidence.

Supported parsers are pypdf for selectable PDF text/layout, python-docx for DOCX paragraphs/tables, openpyxl for XLSX worksheets, and bounded standard-library extraction for CSV and UTF-8 text/Markdown. Pillow validates raster images; optional local Tesseract OCR extracts text from images and scanned PDF pages. OCR needs the Tesseract executable installed separately, with `ATLAS_TESSERACT_CMD` set in `.env` when it is not on PATH. `ATLAS_OCR_LANGUAGES` must name language data installed with Tesseract. Scanned PDF OCR also uses pypdfium2 to render only text-empty pages. Page count, render resolution, OCR page count, per-page/total time, image pixels, uploads, archives, worksheets, rows, columns, and extracted text are bounded.

**Multimodal Studio** sends a validated uploaded image to the configured Gemini Vision model only after the user selects **Analyze image**. The shared supervisor records the vision, retrieval, and report steps. If a Knowledge Library collection is selected, ATLAS can restrict hybrid retrieval to selected indexed documents and combine the model-derived visual observation with retrieved passages in one citation-checked report. The observation is clearly labeled as unverified model output, not an external source. If no relevant passage is found, image analysis is shown on its own. Submitting with a collection may send the bounded observation and retrieved excerpts to the configured Gemini report model; the image itself is sent only to Gemini Vision. Configure `GEMINI_API_KEY` and `GEMINI_VISION_MODEL` in `.env`. OCR indexing is local and does not require Gemini.

**Audio Studio** accepts uncompressed PCM WAV recordings (one or two channels, 8–48 kHz) up to 13 MB and the configured duration limit (`ATLAS_MAX_AUDIO_SECONDS`, default 180 seconds). After submit, the shared supervisor routes audio to the Audio Agent, which uses the stateless Gemini Interactions API for transcription, summary, and language detection. With the configured Gemini report provider, ATLAS can answer a task from a bounded transcript excerpt and optionally combine it with hybrid retrieval from one selected collection and document subset. The task, transcript excerpt, and any selected retrieved passages are sent to the report model; the WAV itself is sent only to Gemini Audio. The UI shows the transcript, provenance, evidence, and agent trace. If a collection is selected, ATLAS stores the original WAV locally and indexes the transcript through the same chunking, embedding, Chroma, BM25, and hybrid-search path used by other collection documents. Set `GEMINI_API_KEY` and optionally `GEMINI_AUDIO_MODEL` in `.env`. `google-genai` 1.55 or newer is required for this endpoint. Audio transcription quality has not been benchmarked; diarization and representative modality-quality evaluation remain open.

**Video Studio** accepts MP4 and WebM clips up to the shared upload limit (`ATLAS_MAX_UPLOAD_MB`, 20 MB by default) and the local duration limit (`ATLAS_MAX_VIDEO_SECONDS`, 180 seconds by default). OpenCV extracts up to `ATLAS_VIDEO_MAX_FRAMES` (8 by default) evenly spaced key frames, scales them to the configured dimension cap, and removes the temporary local video file after decoding. The frames are capped at 1 MB each and 8 MB total by default, previewed in the UI, and sent alongside the clip through Gemini Files API to the configured `GEMINI_VIDEO_MODEL` (default `gemini-3.8-flash`). ATLAS requests deletion of the temporary provider video file after analysis and warns if it cannot confirm deletion. The Video Agent returns a direct answer, summary, a speech transcript when present, and up to 20 timestamped scene notes. It can search one selected collection and document subset with the shared hybrid retriever, then produce one citation-checked report. Selecting a collection also stores the original clip locally and indexes its generated summary, scene notes, transcript, and frame sampling metadata for later retrieval; the sampled JPEGs themselves remain only in the current Streamlit session. Configure `GEMINI_API_KEY`, `GEMINI_VIDEO_MODEL`, `ATLAS_VIDEO_PROCESSING_TIMEOUT_SECONDS`, and optional extraction limits in `.env`. Scene timestamps and descriptions are model-generated and have not been checked against human labels. No live video call or video-quality benchmark has been made.

The Audio Agent uses ATLAS's configured transcript chunker and BM25 to select up to three transcript excerpts relevant to the task before synthesis. Run `python run_audio_evaluation.py` to measure passage Recall@K, Precision@K, NDCG@K, MRR, and warm retrieval latency on a checked-in synthetic fixture. Its output at [reports/data/audio_retrieval_smoke.json](reports/data/audio_retrieval_smoke.json) validates the evaluation pipeline only; it does not measure speech recognition or answer quality.

**Research Workspace** runs the existing Wikipedia retriever and up to three selected document collections as read-only tools. One source uses the RAG route; multiple sources use the research route. The supervisor records a plan, runs hybrid retrieval, retries a failed read-only tool once, and sends up to 12 passages to one report-generation step. Citations are checked against the retrieved source set. Runs use at most 10 trace steps and a 120-second soft deadline between work stages; the Gemini generator has a bounded request timeout and retry. When Gemini is not configured, the page returns retrieved passages without generating a report. Trace storage is opt-in and keeps source IDs, status, and timings without the question, answer, or source text; saved history can be cleared in the page.

The shared task supervisor routes an explicitly attached dataset to the Data Analysis Agent; otherwise, it preserves the RAG or research route selected from the user's knowledge sources. In the Data Analysis Lab, selecting knowledge sources allows the data agent to run local Pandas analysis, retrieve real hybrid-search evidence, and combine both in one cited report. It exposes the selected tools and steps; it does not ask a model to write code. The supervisor does not yet infer every tool from free text, combine image/audio/document/recommendation agents in a single run, or execute external actions. LangGraph is not included because these workflows are bounded sequences without branching or persistent graph state.

**AI Recommendations** uses explicit topics to search selected local collections with the existing dense, BM25, and hybrid retrieval methods. Its content score combines semantic similarity, the number of profile interests matched, and reciprocal rank; each card shows the matched topics and source passage. Interest profiles are saved only when requested and can be forgotten without deleting agent traces. This slice recommends documents already indexed in selected collections; it does not use collaborative filtering or inferred user behavior. The evaluation runner compares dense, BM25, and hybrid rankings with Precision@K, Recall@K, NDCG@K, per-profile catalog coverage, and topic diversity:

```powershell
python run_recommendation_evaluation.py
```

The checked-in fixture reuses four synthetic documents and contains no observed user data. Its saved results at [reports/data/recommendation_smoke_hashing.json](reports/data/recommendation_smoke_hashing.json) exercise the metrics only; they are not representative recommendation-quality measurements.

**Data Analysis Lab** accepts CSV and first-sheet XLSX files up to 20 MB, 50,000 rows, 100 columns, and 1,000,000 cells. It shows a data preview, missing and non-finite values, descriptive statistics, Pearson correlations, potential IQR outliers, duplicate-row counts, cleaning suggestions, and Plotly charts. The shared task supervisor routes an uploaded dataset to the Data Analysis Agent, which maps supported questions to fixed Pandas summaries for missing values, correlations, outliers, cleaning checks, and a named column; the UI displays the selected tool and execution status. Calculations stay local and no generated Python is executed. When you explicitly submit a combined task with selected knowledge sources and Gemini configured, ATLAS may send the bounded analysis result and retrieved excerpts to Gemini for one cited report; the full uploaded dataset is not sent. Analysis does not modify the uploaded data or perform predictive/time-series modeling. An XLSX formula is never evaluated; only a cached result may appear, and Atlas reads the first worksheet. Files and analysis state remain in the active Streamlit session and can be removed with **Clear dataset** or by removing the upload. These are descriptive checks, not causal or statistical-quality guarantees.

The agent smoke runner measures task completion, tool selection, execution status, step count, model-call count, and latency on a small hand-authored synthetic fixture:

```powershell
python run_agent_evaluation.py
```

The saved report is [reports/data/agent_smoke.json](reports/data/agent_smoke.json). The current five-case run measured 1.00 task-completion, tool-selection, and execution-success rates; 2.00 mean steps; zero model calls; and 0.07 ms mean / 0.12 ms P95 agent-route latency. It selected all expected tools and handled the unsupported prediction request explicitly. The fixture validates routing and metric calculation only; it does not establish analytical correctness on real datasets or quality of broad multi-agent tasks.

The current Streamlit screens use the local owner ID `local-user`. The database and service APIs scope collections/documents by owner, but the application has no sign-in or authentication yet; this is a single-user local workflow, not a multi-user security boundary. The initial similarity refusal threshold comes from the configured embedding model and has not been calibrated against uploaded documents; the question screen discloses the threshold used. Re-index controls, extraction precision/recall evaluation, and additional metadata filters beyond recorded source type remain future work.

## How the Wikipedia RAG pipeline works

1. `scraper.py` maintains the project CSV and JSONL documents.
2. `build_index.py` cleans and chunks the documents, keeps source metadata, embeds each chunk with MiniLM by default, and writes the Chroma index.
3. A chat question is searched with dense MiniLM retrieval and BM25 keyword retrieval. Reciprocal Rank Fusion combines the results; country linking can focus retrieval on a named country.
4. The evidence threshold can refuse a question before generation. Otherwise, Gemini receives only the retrieved passages and recent conversation context.
5. The UI displays the answer, citation links, source excerpts, status, and timing information.

The corpus is intentionally limited to the supplied Wikipedia population data; Atlas is not a general web-search system.

## Project layout

- `app.py`, `app_pages/`, `atlas_ui.py`, `atlas_services.py`: Streamlit app, pages, shared provider/service construction, and UI helpers.
- `chatbot.py`, `src/`: ingestion, chunking, embeddings, indexing, hybrid retrieval, Gemini generation, document/OCR processing, vision/audio providers, task supervisor and agents, dataset profiling, shared metadata, and evaluation.
- `app_pages/library.py`, `src/knowledge.py`: collection management, file processing, isolated Chroma indexing, and collection-scoped retrieval.
- `data/`: source CSV and JSONL corpus.
- `eval/ground_truth.json`: 50 evaluation cases (40 answerable and 10 out of scope).
- `reports/`: measured results, charts, answer review sheet, and written evaluation.
- `tests/`: automated tests.
- `run_atlas.bat`: Windows setup and launcher.
- `Dockerfile`, `docker-compose.yml`, `docker-entrypoint.sh`: optional loopback-only, persistent local container setup.

The virtual environment, local Chroma indexes, uploaded originals, SQLite metadata, model cache, secrets, experiment indexes, and preserved backup snapshots are generated or local-only files and are excluded from Git.

## Gemini configuration

Set these values in the private `.env` file:

```dotenv
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.8-flash
```

The project loads `.env` automatically. The key is never included in benchmark results. The checked-in `.env.example` contains no secret.

## Evaluation and tests

Run local retrieval evaluations without making Gemini calls:

```powershell
python -m src.evaluation verify
python run_benchmarks.py chunking --embedder minilm
python run_benchmarks.py retrieval --embedder minilm
python run_benchmarks.py pipeline
python run_benchmarks.py report
```

Compare uploaded-document dense, BM25, and hybrid retrieval on the included labeled smoke fixture:

```powershell
python run_document_evaluation.py --embedding-model hashing --mode all --k 3 --repeats 3
```

The default `hashing` embedder is an offline lexical baseline. The fixture is synthetic and intentionally small; its output in `reports/data/document_retrieval_smoke_hashing.json` proves the evaluation path runs, not production quality. Use `--embedding-model minilm` for a semantic-model experiment when the model is available locally. The report records the fixture hash, per-query rankings, Recall@K, Precision@K, NDCG@K, MRR, and latency.

Run the Gemini answer benchmark only when you want to use API quota. It sends the 50 ground-truth cases to Gemini and writes `reports/data/answer_evaluation.json` and `reports/answer_review.csv`:

```powershell
python run_benchmarks.py answers
python run_benchmarks.py report
```

Review the generated answers manually in `reports/answer_review.csv`. Automated checks do not replace human review of answer relevance and faithfulness.

Run the automated checks:

```powershell
python -m pytest --ignore=tests/test_app.py -q
python -m src.evaluation verify
```

The existing `tests/test_app.py` Streamlit `AppTest` check stalls in the current Windows sandbox (the Knowledge Library page did as well during the earlier run); run it separately in an environment where Streamlit UI tests can complete.

## Measured results

Results below are from the included Windows 11 run on the 50-question ground-truth set. They are small-dataset measurements, not a guarantee for other data.

| Measurement | Result |
|---|---:|
| Selected chunking | Recursive, 150 words / 30 overlap, title header |
| Indexed chunks | 1,180 |
| MiniLM hybrid + location Recall@3 | 0.975 |
| MiniLM hybrid + location MRR | 0.908 |
| MiniLM hybrid + location fact coverage | 1.000 |
| Warm retrieval latency, median / P95 | 13.45 / 17.64 ms |
| Gemini answer fact recall | 0.925 |
| Gemini citations to a relevant source | 0.925 |
| Correct refusal rate on out-of-scope questions | 1.000 |
| Invalid citations / unsupported numbers | 0 / 0 |

The Gemini run used `gemini-3.5-flash-lite`. It answered 37 of 40 answerable cases; Q13, Q23, and Q40 were false refusals and are listed in the answer review file. All 10 out-of-scope cases were refused. Across 41 measured Gemini generations, median / P95 model latency was 2.16 / 8.05 seconds; total response median / P95 across 50 questions was 1.63 / 6.51 seconds. Human review is still needed before treating the automated answer scores as a quality assessment.

The full evaluation, limitations, and saved source results are in [reports/REPORT.md](reports/REPORT.md) and [reports/results_summary.md](reports/results_summary.md). The `hashing` benchmark is an offline lexical baseline, not a semantic embedding model; choose MiniLM when interpreting semantic-search comparisons.

## Verification notes

- The initial repository audit on 2026-11-27 recorded 100 non-UI tests passing. Current verification: **165 non-UI tests passed** with one ChromaDB deprecation warning; the 50-case Wikipedia verifier passed, `pip check` found no broken requirements, and Python compilation passed. Streamlit's page-readiness API reports Data Analysis Lab and Research Workspace as `ready` with isolated temporary storage. No Gemini call is needed for local dataset profiling; the Tesseract executable is not installed here, so OCR tests use a mock engine and real PDF rendering. See [docs/audit.md](docs/audit.md).
- Ground-truth verifier: 50 cases verified.
- `run_atlas.bat` was run on Windows; Streamlit health and root routes returned HTTP 200 and the browser opened. Screenshot-level visual inspection could not be completed in this environment.
- Live Gemini answer evaluation was run successfully with the key from the local `.env`. The key itself is not part of this repository.
- The source code currently has no code license file. The dataset includes text from Wikipedia; source URLs are retained in its metadata. Wikipedia text reuse is subject to Wikimedia's [Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) attribution/share-alike terms. This note does not grant a license to the project code.

## Current limits and next stages

- OCR, image understanding, WAV transcription, bounded MP4/WebM video understanding with local key-frame extraction, RAG/Research/Report orchestration, content-based document recommendations, and descriptive CSV/XLSX analysis are implemented as first slices. No OCR, image, audio, video, agent, or representative recommendation quality suite has been measured. Tesseract must be installed/configured separately, and Gemini image/audio/video/report generation requires API access. Automatic intent planning, frame timestamp accuracy evaluation, collaborative filtering, broader article recommendations, predictive/time-series analysis, and persistent dataset storage remain future work.
- Uploaded files share the configured embedding model. The model identity is recorded with each Chroma collection; changing models requires a new collection or restoring the original setting.
- User document extraction and retrieval need labeled quality datasets. Existing Wikipedia RAG scores remain historical and are not claims about user-document quality.
- Authentication, deletion/re-index lifecycle, stronger document-specific metadata filtering, query rewriting, reranking, and production multi-user deployment remain future work.
- The roadmap and remaining boundaries are tracked in [docs/implementation-plan.md](docs/implementation-plan.md).

