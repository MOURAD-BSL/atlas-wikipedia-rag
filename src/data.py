"""Loading the scraped data (JSONL documents + CSV table)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import CSV_PATH, DOCUMENTS_PATH


def load_documents(path: Path = DOCUMENTS_PATH) -> list[dict[str, Any]]:
    """Read the JSONL documents produced by scraper.py (skips empty texts)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Could not find {path}. Run `python scraper.py` first.")
    documents: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                document = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error
            if str(document.get("text", "")).strip():
                documents.append(document)
    if not documents:
        raise ValueError("The JSONL file contains no non-empty text documents.")
    return documents


def load_table(path: Path = CSV_PATH) -> pd.DataFrame:
    """Read the structured population table (CSV)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Could not find {path}. Run `python scraper.py` first.")
    return pd.read_csv(path)


def file_sha256(path: Path = DOCUMENTS_PATH) -> str:
    """Fingerprint of the source data: lets us detect a stale index."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
