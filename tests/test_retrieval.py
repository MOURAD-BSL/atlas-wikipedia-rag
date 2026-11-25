import numpy as np

from src.retrieval import BM25, LocationLinker, doc_ranking, resolve_followup, tokenize


def test_bm25_ranks_matching_document_first():
    bm = BM25(["the capital of Algeria is Algiers", "Japan is an island country", "Brazil speaks Portuguese"])
    assert int(np.argmax(bm.scores("capital Algiers"))) == 0
    assert bm.scores("zzzz").sum() == 0


def test_tokenize_folds_accents_and_drops_stopwords():
    assert tokenize("The São Paulo of Brazil") == ["sao", "paulo", "brazil"]


def test_location_linker_handles_similar_names(retriever):
    linker = retriever.linker
    assert linker.find("What is the population of Nigeria?") == ["Nigeria"]
    assert linker.find("Niger borders Nigeria") == ["Niger", "Nigeria"]
    assert linker.find("Papua New Guinea") == ["Papua New Guinea"]
    assert linker.find("south sudan and Sudan") == ["South Sudan", "Sudan"]
    assert linker.find("Compare India and China") == ["India", "China"]
    assert linker.find("the USA and the UK") == ["United States", "United Kingdom"]
    assert linker.find("What is the weather in Tokyo?") == []


def test_territory_names_without_parentheses():
    linker = LocationLinker(["Puerto Rico (US)", "Jersey (UK)"])
    assert linker.find("population of Puerto Rico") == ["Puerto Rico (US)"]


def test_followup_resolution(retriever):
    history = [{"question": "What is the population of Algeria?", "answer": "47,400,000 [1]"}]
    query, carried = resolve_followup("And what is its capital?", history, retriever.linker)
    assert carried == ["Algeria"] and "Algeria" in query
    # A new question that names its own country is left alone, as is a long unrelated one.
    assert resolve_followup("What about Morocco?", history, retriever.linker) == ("What about Morocco?", [])
    assert resolve_followup("Tell me everything interesting about the world economy today please", history, retriever.linker)[1] == []
    assert resolve_followup("And its capital?", [], retriever.linker) == ("And its capital?", [])


def test_hybrid_loc_covers_both_countries_in_a_comparison(retriever):
    result = retriever.search("Compare the populations of India and China using the figures in the dataset.", k=6)
    docs = doc_ranking(result.hits)
    assert "population-india" in docs[:4] and "population-china" in docs[:4]


def test_single_population_question_finds_table_document(retriever):
    result = retriever.search("What is the population of Indonesia and what source type is shown?", k=6)
    assert doc_ranking(result.hits)[0] == "population-indonesia"


def test_legacy_mode_keeps_one_chunk_per_document(retriever):
    hits = retriever.search("capital of Algeria", k=6, mode="legacy").hits
    assert len({h.doc_id for h in hits}) == len(hits)


def test_per_doc_limit_and_scores(retriever):
    result = retriever.search("Which countries border Algeria?", k=6, per_doc=2)
    counts = {}
    for h in result.hits:
        counts[h.doc_id] = counts.get(h.doc_id, 0) + 1
        assert h.dense is not None and -1.0 <= h.dense <= 1.0001
    assert max(counts.values()) <= 2
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))


def test_cache_and_cache_key_include_options(retriever):
    first = retriever.search("capital of Morocco", k=4)
    second = retriever.search("  Capital of Morocco ", k=4)
    assert second.cached and [h.chunk_id for h in first.hits] == [h.chunk_id for h in second.hits]
    assert not retriever.search("capital of Morocco", k=5).cached  # different k -> different result
    assert not retriever.search("capital of Morocco", k=4, locations=["Algeria"]).cached  # follow-up context matters


def test_bm25_only_hits_still_get_a_similarity(retriever):
    hits = retriever.search("landlocked Mongolia", k=3, mode="bm25").hits
    assert hits and all(h.bm25 is not None for h in hits)


def test_unknown_mode_is_rejected(retriever):
    import pytest

    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")
