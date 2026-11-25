# Atlas evaluation report

## Run environment and dataset

The measured semantic experiments ran on Windows 11 with Python 3.14.5, PyTorch 2.15.0, Sentence-Transformers 6.3.0, ChromaDB 1.5.9, and Streamlit 1.67.0, using `sentence-transformers/all-MiniLM-L6-v2`. The corpus has 454 JSONL documents and the ground-truth set has 50 cases (40 answerable, 10 out of scope). Ground-truth verification passed.

Machine-readable results are in `reports/data/`; charts and a generated table summary are in this folder. Regenerate the summary and charts with `python run_benchmarks.py report`.

## Chunk-size comparison

Eleven fixed, sentence-aware, and recursive chunk configurations were compared on the same 50 questions with three repeats. Each configuration preserved 100% of source words. Hybrid plus location linking achieved Recall@3 of 0.975 across configurations, while ranking, fact coverage, token truncation, and index size varied.

The selected default is recursive chunks of 150 words with 30 words of overlap and a title header. It produced 1,180 chunks, had no chunks over MiniLM's 256-token limit, and achieved hybrid plus location Recall@3 of 0.975, MRR of 0.908, and retrieved-context fact coverage of 1.000. Recursive 100/20 had higher MRR (0.938) but produced 1,590 chunks and fact coverage of 0.975. Fixed 200/40 truncated 27.2% of embedded chunks; the selected setting truncated none.

## Retrieval comparison

The MiniLM retrieval ablation used the selected chunk configuration and 50 questions, repeated three times (150 timed queries per mode):

| Mode | Recall@3 | MRR | Precision@3 | Fact coverage | Median ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.938 | 0.904 | 0.392 | 1.000 | 10.05 | 12.39 |
| BM25 | 0.900 | 0.813 | 0.375 | 0.963 | 0.25 | 0.42 |
| Hybrid (RRF) | 0.938 | 0.910 | 0.392 | 0.988 | 10.53 | 12.80 |
| Hybrid + location linking | 0.975 | 0.908 | 0.417 | 1.000 | 13.45 | 17.64 |

Location linking improved Recall@3 for questions that name countries. The local pipeline benchmark measured 12.59 ms median and 18.65 ms P95 retrieval latency over 150 warm queries. These timings exclude Gemini generation.

## Refusal calibration

For the 40 answerable and 10 out-of-scope questions, MiniLM similarity scores had AUROC 0.8975. The threshold that maximized balanced accuracy was 0.5437, with balanced accuracy 0.90. The built index records this threshold and the source-data SHA-256 so calibration is not silently reused after source data changes.

The threshold is dataset-specific. Answerable and out-of-scope scores overlap, so the similarity gate is not a guarantee. Gemini is also instructed to refuse when retrieved passages do not support an answer.

## Gemini answer evaluation

The live answer benchmark ran with `gemini-3.5-flash-lite` using the API key from the local `.env`. It evaluated 50 cases and produced `reports/answer_review.csv` for manual review.

| Metric | Result |
|---|---:|
| Answerable questions | 40 |
| Out-of-scope questions | 10 |
| Fact recall | 0.925 |
| All facts correct | 0.925 |
| Answerable questions not refused | 0.925 |
| Has citations | 0.925 |
| Cites relevant document | 0.925 |
| Correct refusal rate on out-of-scope questions | 1.000 |
| Invalid citation rate | 0 |
| Answers with unsupported numbers | 0 |

Three answerable cases (Q13, Q23, Q40) were refused. The manual review columns have not been completed, so these automated checks are not a human judgment of relevance or faithfulness. Across 41 measured generations, model latency was 2.16 seconds median and 8.05 seconds P95. Total response latency over 50 cases was 1.63 seconds median and 6.51 seconds P95; total includes retrieval and generation where generation was attempted.

## Limits and other experiments

The cross-encoder reranker was not run. It remains an optional experiment and is not in the default chat path. Saved `hashing` results are offline lexical baselines, not semantic embedding results. BGE and E5 were not included in the measured successful model comparison.

The answer benchmark uses a small, fixed dataset and automated ground-truth checks. It does not establish general answer quality. Review the generated responses in `reports/answer_review.csv` before drawing conclusions. Generation latency depends on the API, model, network, and quota state.

## Verification

- Full suite: `python -m pytest -q` — 109 passed. The tests use a temporary Chroma index and fake Gemini client; they do not make API calls.
- Ground-truth verifier: 50 cases verified against the supplied corpus.
- A real MiniLM index was built on Windows: 1,180 chunks and 100% word coverage.
- Real retrieval: the India population query returned six passages; the Tokyo weather query was refused by the calibrated gate.
- Windows launcher: Streamlit started; its health endpoint and app root returned HTTP 200 and the browser opened. Screenshot-level visual inspection could not be completed in this environment.
- Focused page check after the performance-page update: rendered without app exceptions, defaulted the chunking selector to MiniLM, and detected the local API key without displaying it.

