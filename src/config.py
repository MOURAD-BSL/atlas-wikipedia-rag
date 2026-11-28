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
_metadata_db = Path(os.getenv("ATLAS_METADATA_DB", DATA_DIR / "atlas_metadata.sqlite3")).expanduser()
METADATA_DB_PATH = _metadata_db if _metadata_db.is_absolute() else BASE_DIR / _metadata_db
_knowledge_vectors = Path(os.getenv("ATLAS_KNOWLEDGE_VECTOR_STORE", DATA_DIR / "knowledge_vectors")).expanduser()
KNOWLEDGE_VECTOR_STORE_PATH = _knowledge_vectors if _knowledge_vectors.is_absolute() else BASE_DIR / _knowledge_vectors
_document_storage = Path(os.getenv("ATLAS_DOCUMENT_STORE", DATA_DIR / "knowledge_documents")).expanduser()
DOCUMENT_STORAGE_PATH = _document_storage if _document_storage.is_absolute() else BASE_DIR / _document_storage
MAX_UPLOAD_BYTES = max(1, int(os.getenv("ATLAS_MAX_UPLOAD_MB", "20"))) * 1024 * 1024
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
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", GEMINI_MODEL).strip() or GEMINI_MODEL
GEMINI_AUDIO_MODEL = os.getenv("GEMINI_AUDIO_MODEL", GEMINI_MODEL).strip() or GEMINI_MODEL
GEMINI_VIDEO_MODEL = os.getenv("GEMINI_VIDEO_MODEL", GEMINI_FALLBACK_MODEL).strip() or GEMINI_FALLBACK_MODEL
ATLAS_VIDEO_PROCESSING_TIMEOUT_SECONDS = max(
    15.0, min(300.0, float(os.getenv("ATLAS_VIDEO_PROCESSING_TIMEOUT_SECONDS", "120")))
)
ATLAS_MAX_VIDEO_SECONDS = max(1, min(600, int(os.getenv("ATLAS_MAX_VIDEO_SECONDS", "180"))))
ATLAS_VIDEO_MAX_FRAMES = max(1, min(16, int(os.getenv("ATLAS_VIDEO_MAX_FRAMES", "8"))))
ATLAS_VIDEO_FRAME_MAX_DIMENSION = max(256, min(2048, int(os.getenv("ATLAS_VIDEO_FRAME_MAX_DIMENSION", "1024"))))
ATLAS_VIDEO_FRAME_JPEG_QUALITY = max(50, min(95, int(os.getenv("ATLAS_VIDEO_FRAME_JPEG_QUALITY", "82"))))
ATLAS_VIDEO_FRAME_MAX_BYTES = max(64 * 1024, min(2 * 1024 * 1024, int(os.getenv("ATLAS_VIDEO_FRAME_MAX_MB", "1")) * 1024 * 1024))
ATLAS_VIDEO_FRAME_MAX_TOTAL_BYTES = max(512 * 1024, min(12 * 1024 * 1024, int(os.getenv("ATLAS_VIDEO_FRAMES_MAX_TOTAL_MB", "8")) * 1024 * 1024))
ATLAS_VIDEO_FRAME_MAX_PIXELS = max(1_000_000, min(32_000_000, int(os.getenv("ATLAS_VIDEO_FRAME_MAX_PIXELS", "12000000"))))
ATLAS_MAX_AUDIO_MB = max(1, min(13, int(os.getenv("ATLAS_MAX_AUDIO_MB", "13"))))
ATLAS_MAX_AUDIO_SECONDS = max(1, min(300, int(os.getenv("ATLAS_MAX_AUDIO_SECONDS", "180"))))
ATLAS_IMAGE_MAX_PIXELS = max(1, int(os.getenv("ATLAS_IMAGE_MAX_PIXELS", "25000000")))
ATLAS_OCR_LANGUAGES = os.getenv("ATLAS_OCR_LANGUAGES", "eng").strip() or "eng"
ATLAS_TESSERACT_CMD = os.getenv("ATLAS_TESSERACT_CMD", "").strip()
ATLAS_OCR_PAGE_TIMEOUT_SECONDS = max(1.0, float(os.getenv("ATLAS_OCR_PAGE_TIMEOUT_SECONDS", "8")))
ATLAS_OCR_TOTAL_TIMEOUT_SECONDS = max(1.0, float(os.getenv("ATLAS_OCR_TOTAL_TIMEOUT_SECONDS", "45")))
ATLAS_OCR_MAX_PAGES = max(1, int(os.getenv("ATLAS_OCR_MAX_PAGES", "20")))
ATLAS_OCR_RENDER_SCALE = max(0.5, float(os.getenv("ATLAS_OCR_RENDER_SCALE", "2.0")))

REFUSAL = "I cannot answer this from the scraped Wikipedia data."
