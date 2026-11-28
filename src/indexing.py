"""Create / open persistent ChromaDB indexes (shared by build_index.py and the benchmarks)."""

from __future__ import annotations

import json
import gc
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .chunking import Chunk, ChunkConfig
from .config import COLLECTION_NAME
from .embeddings import EmbeddingProvider, resolve_spec, rss_mb

MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = 2


def _client(path: Path):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def _create_collection(client, name: str):
    try:  # chromadb >= 1.0
        return client.create_collection(name=name, configuration={"hnsw": {"space": "cosine"}})
    except TypeError:  # older chromadb
        return client.create_collection(name=name, metadata={"hnsw:space": "cosine"})


def _close_persistent_clients() -> None:
    """Release Chroma's SQLite and HNSW file handles before Windows moves the index folder."""
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        systems = list(SharedSystemClient._identifier_to_system.values())
        for system in systems:
            system.stop()
        SharedSystemClient.clear_system_cache()
    finally:
        gc.collect()


def create_index(
    chunks: list[Chunk],
    embedder: EmbeddingProvider,
    path: Path,
    chunk_config: ChunkConfig,
    *,
    documents_count: int,
    data_sha256: str,
    collection_name: str = COLLECTION_NAME,
    similarity_threshold: float | None = None,
    threshold_calibrated: bool | None = None,
    embed_batch_size: int = 32,
    add_batch_size: int = 128,
    log: Any = print,
) -> dict[str, Any]:
    """Embed all chunks and persist them in a *new* Chroma store at `path`. Returns the manifest.

    The caller is responsible for making sure `path` does not hold an index we care about
    (build_index.py moves old indexes into vector_store_backups/ first).
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    spec = embedder.spec
    client = _client(path)
    collection = _create_collection(client, collection_name)

    embedder.load()
    rss_before = rss_mb()
    t_total = time.perf_counter()
    embed_seconds = 0.0
    add_seconds = 0.0
    for start in range(0, len(chunks), add_batch_size):
        batch = chunks[start : start + add_batch_size]
        t = time.perf_counter()
        vectors = embedder.encode_passages([c.embed_text for c in batch], batch_size=embed_batch_size)
        embed_seconds += time.perf_counter() - t
        t = time.perf_counter()
        collection.add(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[c.metadata for c in batch],
            embeddings=vectors.tolist(),
        )
        add_seconds += time.perf_counter() - t
        log(f"Indexed chunks: {min(start + add_batch_size, len(chunks))}/{len(chunks)}")
    total_seconds = time.perf_counter() - t_total

    threshold = spec.default_threshold if similarity_threshold is None else similarity_threshold
    calibrated = spec.threshold_calibrated if threshold_calibrated is None else threshold_calibrated
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "collection_name": collection_name,
        "embedding_key": spec.key,
        "embedding_model": spec.model_name,
        "embedding_dim": embedder.dim,
        "query_prefix": spec.query_prefix,
        "passage_prefix": spec.passage_prefix,
        "chunk_method": chunk_config.method,
        "chunk_size": chunk_config.size,
        "chunk_overlap": chunk_config.overlap,
        "chunk_header": chunk_config.header,
        # Kept for compatibility with the original manifest / app:
        "chunk_words": chunk_config.size,
        "overlap_words": chunk_config.overlap,
        "document_count": documents_count,
        "chunk_count": len(chunks),
        "data_sha256": data_sha256,
        "similarity_threshold": threshold,
        "threshold_calibrated": calibrated,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timings_seconds": {
            "embedding": round(embed_seconds, 3),
            "chroma_insert": round(add_seconds, 3),
            "total": round(total_seconds, 3),
        },
        "rss_delta_mb": round(rss_mb() - rss_before, 1),
    }
    write_manifest(path, manifest)
    _close_persistent_clients()
    return manifest


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    (Path(path) / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_manifest(path: Path) -> dict[str, Any]:
    file = Path(path) / MANIFEST_NAME
    if not file.is_file():
        return {}
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def open_collection(path: Path, collection_name: str):
    client = _client(Path(path))
    return client.get_collection(name=collection_name)


def manifest_embedding_spec(manifest: dict[str, Any]):
    """Embedding spec recorded in the manifest (works for old v1 manifests too)."""
    spec = resolve_spec(str(manifest.get("embedding_key") or manifest.get("embedding_model") or "minilm"))
    return spec
