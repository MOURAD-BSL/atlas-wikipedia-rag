# Atlas: Wikipedia RAG Chatbot

Atlas is a small Streamlit chatbot that answers questions from a fixed collection of Wikipedia population pages. It retrieves passages from a local vector index, combines semantic and keyword search, and uses Gemini to produce cited answers. If the passages do not support an answer, Atlas refuses. Without a Gemini API key, retrieval and source viewing still work.

## Features

- Streamlit chat with conversation history and visible retrieval/generation stages.
- CSV and JSONL ingestion, text cleanup, configurable chunking, MiniLM embeddings, and a persistent Chroma index.
- Dense semantic search, BM25 keyword search, and Reciprocal Rank Fusion with country/location linking.
- Gemini answers grounded in retrieved excerpts, with citations and an evidence-based refusal gate.
- Benchmark pages and saved results for chunking, retrieval, latency, refusal calibration, and Gemini answer evaluation.
- Windows launcher that checks Python and dependencies, prepares a virtual environment, builds a missing index, and opens the app.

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

## How the RAG pipeline works

1. `scraper.py` maintains the project CSV and JSONL documents.
2. `build_index.py` cleans and chunks the documents, keeps source metadata, embeds each chunk with MiniLM by default, and writes the Chroma index.
3. A chat question is searched with dense MiniLM retrieval and BM25 keyword retrieval. Reciprocal Rank Fusion combines the results; country linking can focus retrieval on a named country.
4. The evidence threshold can refuse a question before generation. Otherwise, Gemini receives only the retrieved passages and recent conversation context.
5. The UI displays the answer, citation links, source excerpts, status, and timing information.

The corpus is intentionally limited to the supplied Wikipedia population data; Atlas is not a general web-search system.

## Project layout

- `app.py`, `app_pages/`, `atlas_ui.py`: Streamlit app and pages.
- `chatbot.py`, `src/`: ingestion, chunking, embeddings, indexing, retrieval, Gemini generation, and evaluation.
- `data/`: source CSV and JSONL corpus.
- `eval/ground_truth.json`: 50 evaluation cases (40 answerable and 10 out of scope).
- `reports/`: measured results, charts, answer review sheet, and written evaluation.
- `tests/`: automated tests.
- `run_atlas.bat`: Windows setup and launcher.

The virtual environment, local Chroma index, model cache, secrets, experiment indexes, and preserved backup snapshots are generated or local-only files and are excluded from Git.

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

Run the Gemini answer benchmark only when you want to use API quota. It sends the 50 ground-truth cases to Gemini and writes `reports/data/answer_evaluation.json` and `reports/answer_review.csv`:

```powershell
python run_benchmarks.py answers
python run_benchmarks.py report
```

Review the generated answers manually in `reports/answer_review.csv`. Automated checks do not replace human review of answer relevance and faithfulness.

Run the automated checks:

```powershell
python -m pytest -q
python -m src.evaluation verify
```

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

- Full test suite: **109 passed** on Windows 11. A focused Streamlit page check after the benchmark-page update also rendered without app exceptions.
- Ground-truth verifier: 50 cases verified.
- `run_atlas.bat` was run on Windows; Streamlit health and root routes returned HTTP 200 and the browser opened. Screenshot-level visual inspection could not be completed in this environment.
- Live Gemini answer evaluation was run successfully with the key from the local `.env`. The key itself is not part of this repository.
- The source code currently has no code license file. The dataset includes text from Wikipedia; source URLs are retained in its metadata. Wikipedia text reuse is subject to Wikimedia's [Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) attribution/share-alike terms. This note does not grant a license to the project code.

