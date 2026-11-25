"""Document-splitting strategies.

Three methods are implemented and compared in `reports/`:

* ``fixed``     - Method A: windows of N words with M words of overlap (the original Atlas method).
* ``sentence``  - Method B: whole sentences grouped up to N words; the last sentences of a chunk
                  (up to M words) are repeated at the start of the next one.
* ``recursive`` - Method C: keep paragraphs whole when they fit; otherwise fall back to
                  sentences, and finally to words. Same overlap rule as Method B.

Any method can additionally use a *contextual header* (Method D): the document title is added
to the text that is embedded / BM25-indexed (not to the text shown to the user). Wikipedia chunks
from the middle of an article often never mention the country name, so the header lets a question
such as "What does the Algeria article say about its geography?" still find them.

All chunkers work on word *spans* (start, end) of ``text.split()``, which makes it easy to check
that no content is lost (``coverage``) and that chunk text is an exact slice of the source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

METHODS = ("fixed", "sentence", "recursive")

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "st", "no", "vs", "etc", "jr", "sr", "mt", "ft", "inc",
    "ltd", "co", "ca", "approx", "fig", "vol", "dept", "gen", "col", "lt", "sgt", "capt", "u.s",
    "u.k", "e.g", "i.e", "c", "cf", "al",
}
_BOUNDARY = re.compile(r"([.!?][\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9])")


@dataclass(frozen=True)
class ChunkConfig:
    method: str = "recursive"
    size: int = 150  # target maximum words per chunk (sentence/recursive may exceed it by size//8)
    overlap: int = 30  # words repeated between neighbouring chunks (upper bound for sentence units)
    header: bool = False  # add the document title to the embedded text

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"Unknown chunking method '{self.method}'. Choose from {METHODS}.")
        if self.size <= 0 or self.overlap < 0 or self.overlap >= self.size:
            raise ValueError("Use size > overlap >= 0.")

    @property
    def name(self) -> str:
        return f"{self.method}-{self.size}-{self.overlap}" + ("-hdr" if self.header else "")

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "size": self.size, "overlap": self.overlap, "header": self.header}


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str  # shown to the user and sent to Gemini
    header: str  # added to the embedded text only (may be empty)
    chunk_number: int
    word_count: int
    metadata: dict[str, Any]

    @property
    def embed_text(self) -> str:
        return f"{self.header}\n{self.text}" if self.header else self.text


# --------------------------------------------------------------------------- sentence handling
def split_sentences(paragraph: str) -> list[str]:
    """Rule-based sentence splitter that avoids cutting after common abbreviations/initials."""
    sentences: list[str] = []
    start = 0
    for match in _BOUNDARY.finditer(paragraph):
        end = match.end(1)
        tokens = paragraph[start:end].split()
        last = tokens[-1].rstrip(".!?\"')]").lower() if tokens else ""
        if match.group(1).startswith(".") and (last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha())):
            continue
        sentences.append(paragraph[start:end].strip())
        start = match.end()
    tail = paragraph[start:].strip()
    if tail:
        sentences.append(tail)
    return [s for s in sentences if s]


def structure(text: str) -> list[list[int]]:
    """Return paragraphs -> sentences -> word counts. The totals add up to len(text.split())."""
    paragraphs: list[list[int]] = []
    for paragraph in re.split(r"\n\s*\n|\n", text):
        if not paragraph.strip():
            continue
        counts = [len(sentence.split()) for sentence in split_sentences(paragraph)]
        counts = [c for c in counts if c > 0]
        if counts:
            paragraphs.append(counts)
    return paragraphs


def _split_oversize(count: int, size: int) -> list[int]:
    """Break a unit longer than `size` into pieces of at most `size` words."""
    pieces = [size] * (count // size)
    if count % size:
        pieces.append(count % size)
    return pieces


def _merge(units: list[int], size: int, overlap: int) -> list[tuple[int, int]]:
    """Greedily group units (word counts) into chunks of <= size words with trailing overlap.

    Returns (first_unit, last_unit_exclusive) ranges. A new chunk always starts at least one unit
    after the previous start, so the loop always terminates.
    """
    ranges: list[tuple[int, int]] = []
    i, n = 0, len(units)
    while i < n:
        j, total = i, 0
        while j < n and total + units[j] <= size:
            total += units[j]
            j += 1
        if j == i:  # defensive: a unit larger than size
            j = i + 1
        ranges.append((i, j))
        if j >= n:
            break
        k, carried = j, 0
        while k > i + 1 and carried + units[k - 1] <= overlap:
            carried += units[k - 1]
            k -= 1
        i = k
    return ranges


def _absorb_small(spans: list[tuple[int, int]], min_words: int) -> list[tuple[int, int]]:
    """Merge orphan chunks (e.g. the 5-word line "Wikipedia article about X.") into a neighbour.

    A chunk can therefore exceed `size` by at most `min_words` words.
    """
    spans = list(spans)
    changed = True
    while changed and len(spans) > 1:
        changed = False
        for i, (a, b) in enumerate(spans):
            if b - a < min_words:
                if i + 1 < len(spans):
                    spans[i : i + 2] = [(a, spans[i + 1][1])]
                else:
                    spans[i - 1 : i + 1] = [(spans[i - 1][0], b)]
                changed = True
                break
    return spans


def _spans_from_units(units: list[int], size: int, overlap: int) -> list[tuple[int, int]]:
    offsets = [0]
    for count in units:
        offsets.append(offsets[-1] + count)
    spans = [(offsets[a], offsets[b]) for a, b in _merge(units, size, overlap)]
    return _absorb_small(spans, max(1, size // 8))


# --------------------------------------------------------------------------- the three methods
def spans_fixed(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    total = len(text.split())
    step = size - overlap
    spans = []
    for start in range(0, total, step):
        spans.append((start, min(start + size, total)))
        if start + size >= total:
            break
    return spans


def spans_sentence(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    units: list[int] = []
    for paragraph in structure(text):
        for count in paragraph:
            units.extend(_split_oversize(count, size) if count > size else [count])
    return _spans_from_units(units, size, overlap)


def spans_recursive(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    units: list[int] = []
    for paragraph in structure(text):
        total = sum(paragraph)
        if total <= size:
            units.append(total)  # whole paragraph stays together
            continue
        for count in paragraph:  # too long: fall back to sentences, then words
            units.extend(_split_oversize(count, size) if count > size else [count])
    return _spans_from_units(units, size, overlap)


_SPANNERS: dict[str, Callable[[str, int, int], list[tuple[int, int]]]] = {
    "fixed": spans_fixed,
    "sentence": spans_sentence,
    "recursive": spans_recursive,
}


def chunk_spans(text: str, config: ChunkConfig) -> list[tuple[int, int]]:
    if not text.split():
        return []
    return _SPANNERS[config.method](text, config.size, config.overlap)


def split_text(text: str, config: ChunkConfig) -> list[str]:
    words = text.split()
    return [" ".join(words[a:b]) for a, b in chunk_spans(text, config)]


def coverage(text: str, config: ChunkConfig) -> float:
    """Fraction of the document's words that appear in at least one chunk (should be 1.0)."""
    total = len(text.split())
    if total == 0:
        return 1.0
    covered = [False] * total
    for a, b in chunk_spans(text, config):
        for index in range(a, b):
            covered[index] = True
    return sum(covered) / total


def build_chunks(documents: list[dict[str, Any]], config: ChunkConfig) -> list[Chunk]:
    """Split every document and attach the citation metadata used by the retriever."""
    chunks: list[Chunk] = []
    for document in documents:
        text = str(document.get("text", ""))
        header = str(document.get("title", "")) if config.header else ""
        for number, piece in enumerate(split_text(text, config)):
            chunks.append(
                Chunk(
                    chunk_id=f"{document['id']}-chunk-{number:04d}",
                    doc_id=str(document["id"]),
                    text=piece,
                    header=header,
                    chunk_number=number,
                    word_count=len(piece.split()),
                    metadata={
                        "doc_id": str(document["id"]),
                        "source_title": str(document.get("source_title", document.get("title", "Wikipedia"))),
                        "source_url": str(document.get("source_url", "")),
                        "document_title": str(document.get("title", "")),
                        "document_type": str(document.get("document_type", "article")),
                        "location": str(document.get("location", "")),
                        "chunk_number": int(number),
                        "word_count": len(piece.split()),
                        "header": header,
                    },
                )
            )
    if not chunks:
        raise ValueError("No text chunks were produced. Check the scraped documents.")
    return chunks


def chunk_statistics(chunks: list[Chunk], documents: list[dict[str, Any]], config: ChunkConfig) -> dict[str, Any]:
    """Descriptive statistics used in the chunking comparison."""
    import statistics

    lengths = [c.word_count for c in chunks]
    covered_docs = {c.doc_id for c in chunks}
    coverage_values = [coverage(str(d.get("text", "")), config) for d in documents]
    articles = [c for c in chunks if c.metadata["document_type"] == "country_article"]
    art_lengths = [c.word_count for c in articles] or [0]
    return {
        "chunks": len(chunks),
        "article_chunks": len(articles),
        "mean_words": round(statistics.fmean(lengths), 1),
        "median_words": statistics.median(lengths),
        "min_words": min(lengths),
        "max_words": max(lengths),
        "article_mean_words": round(statistics.fmean(art_lengths), 1),
        "article_min_words": min(art_lengths),
        "article_max_words": max(art_lengths),
        "docs_with_chunks": len(covered_docs),
        "documents": len(documents),
        "word_coverage": round(statistics.fmean(coverage_values), 4),
        "chunks_over_target_words": sum(1 for n in lengths if n > config.size),
        "mid_sentence_start_pct": round(100 * _mid_sentence_share(chunks), 1),
    }


def _mid_sentence_share(chunks: list[Chunk]) -> float:
    """Share of chunks that start with a lowercase letter (a cheap sign of a mid-sentence cut)."""
    starts = [c.text[:1] for c in chunks if c.text]
    return sum(1 for s in starts if s.islower()) / max(1, len(starts))
