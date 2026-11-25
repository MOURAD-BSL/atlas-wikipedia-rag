import numpy as np

from src.embeddings import BGE_QUERY_INSTRUCTION, Embedder, get_embedder, resolve_spec


class Recorder:
    """Stands in for a SentenceTransformer and records exactly what text it was given."""

    def __init__(self):
        self.seen = []

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        return np.ones((len(texts), 4), dtype=np.float32)


def test_e5_prefixes():
    rec = Recorder()
    emb = Embedder(resolve_spec("e5-small"), model=rec)
    emb.encode_queries(["capital of Algeria?"])
    emb.encode_passages(["Algiers is the capital."])
    assert rec.seen == ["query: capital of Algeria?", "passage: Algiers is the capital."]


def test_bge_prefixes_only_queries():
    rec = Recorder()
    emb = Embedder(resolve_spec("BAAI/bge-small-en-v1.5"), model=rec)  # resolved from the HF name
    emb.encode_queries(["q"])
    emb.encode_passages(["p"])
    assert rec.seen == [BGE_QUERY_INSTRUCTION + "q", "p"]


def test_minilm_has_no_prefix():
    rec = Recorder()
    emb = Embedder(resolve_spec("sentence-transformers/all-MiniLM-L6-v2"), model=rec)
    emb.encode_queries(["q"])
    emb.encode_passages(["p"])
    assert rec.seen == ["q", "p"]


def test_resolve_spec_by_key_and_name_and_unknown():
    assert resolve_spec("minilm").model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert resolve_spec("intfloat/e5-small-v2").key == "e5-small"
    unknown = resolve_spec("someone/custom-model")
    assert unknown.query_prefix == "" and unknown.model_name == "someone/custom-model"


def test_hashing_embedder_is_normalised_and_deterministic():
    emb = get_embedder("hashing")
    a = emb.encode_passages(["Algeria is in North Africa", "Japan is an island country"])
    b = emb.encode_passages(["Algeria is in North Africa", "Japan is an island country"])
    assert a.shape == (2, 1024)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(a, b)
    assert (a[0] @ a[0]) > (a[0] @ a[1])
