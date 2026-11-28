"""Local, query-aware retrieval over transcript chunks using ATLAS BM25 and chunking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from . import config
from .chunking import ChunkConfig, split_text
from .retrieval import BM25


@dataclass(frozen=True)
class RankedTranscriptPassage:
    """One transcript passage ranked for a question with its stable chunk index and BM25 score."""

    chunk_index: int
    text: str
    score: float


def rank_text_passages(
    question: str,
    passages: Sequence[str],
    *,
    top_k: int = 3,
) -> list[RankedTranscriptPassage]:
    """Rank transcript passages using the same BM25 implementation as collection retrieval."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question to find relevant transcript passages.")
    if (
        isinstance(passages, (str, bytes))
        or not passages
        or any(not isinstance(passage, str) or not passage.strip() for passage in passages)
    ):
        raise ValueError("Transcript passages must be non-empty text.")
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")
    scores = BM25(passages).scores(question.strip())
    ranked = sorted(range(len(passages)), key=lambda index: (-float(scores[index]), index))[:top_k]
    return [
        RankedTranscriptPassage(index, passages[index], float(scores[index]))
        for index in ranked
    ]


def rank_transcript_chunks(
    question: str,
    transcript: str,
    *,
    top_k: int = 3,
    chunk_config: ChunkConfig | None = None,
) -> list[RankedTranscriptPassage]:
    """Split a bounded transcript with the configured ATLAS chunker and rank its segments."""
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("Transcript text cannot be empty.")
    if type(top_k) is not int or not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")
    selected_config = chunk_config or ChunkConfig(
        config.CHUNK_METHOD,
        config.CHUNK_SIZE,
        config.CHUNK_OVERLAP,
    )
    passages = split_text(transcript, selected_config)
    return rank_text_passages(question, passages, top_k=min(top_k, len(passages)))
