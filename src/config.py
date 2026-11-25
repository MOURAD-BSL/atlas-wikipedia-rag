"""Central configuration: paths and defaults. Everything can be overridden in `.env`."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# ----- Paths -----
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_PATH = DATA_DIR / "wikipedia_documents.jsonl"
CSV_PATH = DATA_DIR / "wikipedia_data.csv"
VECTOR_STORE_PATH = Path(os.getenv("ATLAS_VECTOR_STORE", BASE_DIR / "vector_store"))
BACKUP_DIR = BASE_DIR / "vector_store_backups"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
REPORTS_DIR = BASE_DIR / "reports"
RESULTS_DIR = REPORTS_DIR / "data"
FIGURES_DIR = REPORTS_DIR / "figures"
GROUND_TRUTH_PATH = BASE_DIR / "eval" / "ground_truth.json"

COLLECTION_NAME = "wikipedia_population_articles"

# ----- Index configuration (used by build_index.py; the app reads the manifest instead) -----
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "minilm")
CHUNK_METHOD = os.getenv("CHUNK_METHOD", "recursive")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "150"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))
CHUNK_HEADER = os.getenv("CHUNK_HEADER", "1").strip().lower() in {"1", "true", "yes"}

# ----- Retrieval -----
TOP_K = max(1, int(os.getenv("TOP_K", "6")))
MAX_CHUNKS_PER_DOC = max(1, int(os.getenv("MAX_CHUNKS_PER_DOC", "2")))
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid+loc")
# Empty = use the threshold stored in the index manifest (calibrated per embedding model).
_threshold_env = os.getenv("MIN_SIMILARITY", "").strip()
MIN_SIMILARITY_OVERRIDE = float(_threshold_env) if _threshold_env else None
RETRIEVAL_CACHE_SIZE = 32

# ----- Gemini -----
# If the configured Gemini model returns 404, the generator tries the configured fallback.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash").strip()
GEMINI_TIMEOUT_SECONDS = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "3"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "700"))

REFUSAL = "I cannot answer this from the scraped Wikipedia data."
