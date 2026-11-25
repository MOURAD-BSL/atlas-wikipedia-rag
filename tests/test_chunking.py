import pytest

from src.chunking import (ChunkConfig, build_chunks, chunk_spans, chunk_statistics, coverage, split_sentences, split_text, structure)

ALL = [ChunkConfig(m, s, o, h) for m in ("fixed", "sentence", "recursive") for s, o in ((100, 20), (150, 30), (180, 35)) for h in (False, True)]


def test_baseline_reproduces_original_997_chunks(documents):
    """The original index had 997 chunks (manifest.json): fixed 180/35 must reproduce that exactly."""
    assert len(build_chunks(documents, ChunkConfig("fixed", 180, 35))) == 997


@pytest.mark.parametrize("config", ALL, ids=lambda c: c.name)
def test_no_content_is_lost(documents, config):
    for doc in documents:
        assert coverage(doc["text"], config) == 1.0


@pytest.mark.parametrize("config", ALL, ids=lambda c: c.name)
def test_chunks_are_exact_slices_and_bounded(documents, config):
    slack = 0 if config.method == "fixed" else config.size // 8
    for doc in documents[:80] + documents[-20:]:
        words = doc["text"].split()
        for (a, b), text in zip(chunk_spans(doc["text"], config), split_text(doc["text"], config)):
            assert text.split() == words[a:b]
            assert 0 < b - a <= config.size + slack


def test_sentence_methods_never_start_mid_sentence(documents):
    for method in ("sentence", "recursive"):
        chunks = build_chunks(documents, ChunkConfig(method, 150, 30))
        stats = chunk_statistics(chunks, documents, ChunkConfig(method, 150, 30))
        assert stats["mid_sentence_start_pct"] < 1.0


def test_fixed_chunks_do_start_mid_sentence(documents):
    cfg = ChunkConfig("fixed", 150, 30)
    assert chunk_statistics(build_chunks(documents, cfg), documents, cfg)["mid_sentence_start_pct"] > 20


def test_overlap_is_present_between_neighbours():
    text = " ".join(f"Sentence number {i} has exactly seven words here." for i in range(60))
    spans = chunk_spans(text, ChunkConfig("sentence", 60, 16))
    assert len(spans) > 3
    assert all(spans[i + 1][0] < spans[i][1] for i in range(len(spans) - 1))


def test_recursive_keeps_short_paragraphs_whole():
    para = "Alpha beta gamma. Delta epsilon zeta."
    text = "\n\n".join([para] * 6)
    chunks = split_text(text, ChunkConfig("recursive", 20, 0))
    assert all(c.count("Alpha") == c.count("Delta") for c in chunks)  # no paragraph cut in half


def test_orphan_title_line_is_absorbed(documents):
    chunks = build_chunks(documents, ChunkConfig("recursive", 150, 30))
    assert not any(c.text.startswith("Wikipedia article about") and c.word_count < 10 for c in chunks)


def test_header_changes_embedded_text_only(documents):
    plain = build_chunks(documents[:5], ChunkConfig("recursive", 150, 30))
    header = build_chunks(documents[:5], ChunkConfig("recursive", 150, 30, True))
    assert [c.text for c in plain] == [c.text for c in header]
    assert all(c.embed_text.startswith(documents[0]["title"]) for c in header if c.doc_id == documents[0]["id"])


def test_sentence_splitter_handles_abbreviations():
    parts = split_sentences("The U.S. is large. Dr. Smith went to St. Louis. It has 3.5 million people. J. R. Tolkien wrote it!")
    assert parts == ["The U.S. is large.", "Dr. Smith went to St. Louis.", "It has 3.5 million people.", "J. R. Tolkien wrote it!"]


def test_structure_word_counts_match():
    text = "First para one. Two.\n\nSecond para here."
    assert sum(sum(p) for p in structure(text)) == len(text.split())


def test_invalid_configs():
    with pytest.raises(ValueError):
        ChunkConfig("fixed", 100, 100)
    with pytest.raises(ValueError):
        ChunkConfig("nope", 100, 10)


def test_chunk_ids_metadata(documents):
    chunks = build_chunks(documents[:3], ChunkConfig("fixed", 180, 35))
    assert chunks[0].chunk_id == f"{documents[0]['id']}-chunk-0000"
    for key in ("source_title", "source_url", "document_title", "document_type", "location", "chunk_number", "doc_id"):
        assert key in chunks[0].metadata
