import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import ChunkConfig, build_chunks  # noqa: E402
from src.data import file_sha256, load_documents  # noqa: E402
from src.embeddings import get_embedder  # noqa: E402
from src.indexing import create_index  # noqa: E402

TEST_CONFIG = ChunkConfig("recursive", 150, 30, True)


@pytest.fixture(scope="session")
def documents():
    return load_documents()


@pytest.fixture(scope="session")
def embedder():
    return get_embedder("hashing")


@pytest.fixture(scope="session")
def index_dir(tmp_path_factory, documents, embedder):
    """A real Chroma index built with the offline embedder (so tests need no internet)."""
    path = tmp_path_factory.mktemp("index") / "vector_store"
    chunks = build_chunks(documents, TEST_CONFIG)
    create_index(chunks, embedder, path, TEST_CONFIG, documents_count=len(documents), data_sha256=file_sha256(), log=lambda *_: None)
    return path


@pytest.fixture()
def retriever(index_dir, embedder):
    from src.indexing import open_collection, read_manifest
    from src.retrieval import Retriever

    manifest = read_manifest(index_dir)
    return Retriever(open_collection(index_dir, manifest["collection_name"]), embedder, cache_size=8)
