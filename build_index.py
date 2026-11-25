"""Build the persistent ChromaDB index ONCE from the scraped JSONL documents.

    python build_index.py                 # builds the index if none exists (does nothing if it is up to date)
    python build_index.py --rebuild       # rebuild after changing data / chunking / embedding model
                                          # (the old index is moved to vector_store_backups/, never deleted)

Safety rules:
* The website never calls this script. It only *loads* the index.
* An existing index is never overwritten without --rebuild, and even then it is backed up first.
* The new index is built in a temporary folder and only swapped in when it is complete.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from src import config
from src.chunking import METHODS, ChunkConfig, build_chunks, chunk_statistics
from src.data import file_sha256, load_documents
from src.embeddings import get_embedder
from src.indexing import create_index, read_manifest

CALIBRATION_PATH = config.RESULTS_DIR / "calibration.json"


def calibrated_threshold(embedding_key: str, chunk_name: str, data_sha256: str) -> float | None:
    """Threshold measured by `python run_benchmarks.py calibrate`, if available for this exact setup."""
    try:
        data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        entry = data.get(f"{embedding_key}|{chunk_name}")
        if entry and entry.get("data_sha256") == data_sha256:
            return float(entry["threshold"])
        return None
    except (OSError, ValueError, KeyError):
        return None


def index_is_current(
    manifest: dict, chunk_config: ChunkConfig, model_name: str, data_hash: str,
    similarity_threshold: float, threshold_calibrated: bool,
) -> bool:
    return bool(manifest) and (
        manifest.get("embedding_model") == model_name
        and manifest.get("chunk_method") == chunk_config.method
        and manifest.get("chunk_size") == chunk_config.size
        and manifest.get("chunk_overlap") == chunk_config.overlap
        and bool(manifest.get("chunk_header")) == chunk_config.header
        and manifest.get("data_sha256") == data_hash
        and float(manifest.get("similarity_threshold", -1)) == similarity_threshold
        and bool(manifest.get("threshold_calibrated", False)) == threshold_calibrated
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Atlas ChromaDB index.")
    parser.add_argument("--chunking", choices=METHODS, default=config.CHUNK_METHOD)
    parser.add_argument("--size", type=int, default=config.CHUNK_SIZE, help="target words per chunk")
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP, help="overlap in words")
    parser.add_argument("--header", dest="header", action="store_true", default=config.CHUNK_HEADER, help="embed the document title with each chunk")
    parser.add_argument("--no-header", dest="header", action="store_false")
    parser.add_argument("--embedding", default=config.EMBEDDING_MODEL, help="registry key (minilm, bge-small, e5-small, multi-qa-minilm) or Hugging Face name")
    parser.add_argument("--output", type=Path, default=config.VECTOR_STORE_PATH, help="index folder (default: vector_store/)")
    parser.add_argument("--rebuild", action="store_true", help="replace an existing index (it is backed up first)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunk_config = ChunkConfig(args.chunking, args.size, args.overlap, args.header)
    embedder = get_embedder(args.embedding)
    spec = embedder.spec
    target = Path(args.output)
    data_hash = file_sha256()
    manifest = read_manifest(target)
    threshold = calibrated_threshold(spec.key, chunk_config.name, data_hash)
    active_threshold = spec.default_threshold if threshold is None else threshold
    threshold_calibrated = spec.threshold_calibrated if threshold is None else True

    if manifest and index_is_current(
        manifest, chunk_config, spec.model_name, data_hash, active_threshold, threshold_calibrated,
    ):
        print(f"The index in {target} is already up to date ({manifest['chunk_count']} chunks, "
              f"{manifest['embedding_model']}, {chunk_config.name}). Nothing to do.")
        return
    if target.exists() and any(target.iterdir()) and not args.rebuild:
        print(f"An index already exists in {target} but it was built with a different configuration or older data.")
        print("It was NOT touched. To replace it (a backup is made first) run:  python build_index.py --rebuild")
        raise SystemExit(2)

    documents = load_documents()
    chunks = build_chunks(documents, chunk_config)
    stats = chunk_statistics(chunks, documents, chunk_config)
    print(f"Loaded {len(documents)} scraped documents.")
    print(f"Chunking {chunk_config.name}: {stats['chunks']} chunks, mean {stats['mean_words']} words, word coverage {stats['word_coverage']:.0%}.")
    print(f"Loading embedding model: {spec.model_name}")
    t0 = time.perf_counter()
    embedder.load()
    print(f"Model loaded in {time.perf_counter() - t0:.1f}s.")

    building = target.with_name(target.name + ".building")
    if building.exists():
        shutil.rmtree(building)
    new_manifest = create_index(
        chunks, embedder, building, chunk_config, documents_count=len(documents), data_sha256=data_hash,
        similarity_threshold=active_threshold, threshold_calibrated=threshold_calibrated,
    )

    if target.exists() and any(target.iterdir()):
        config.BACKUP_DIR.mkdir(exist_ok=True)
        backup = config.BACKUP_DIR / f"{target.name}_{datetime.now():%Y%m%d_%H%M%S}"
        shutil.move(str(target), str(backup))
        print(f"Previous index backed up to {backup}")
    elif target.exists():
        target.rmdir()
    shutil.move(str(building), str(target))

    print("\nIndexing completed successfully.")
    print(f"Persistent vector store: {target}")
    print(f"Embedding {new_manifest['timings_seconds']['embedding']}s, total {new_manifest['timings_seconds']['total']}s, "
          f"refusal threshold {new_manifest['similarity_threshold']}"
          f"{'' if new_manifest['threshold_calibrated'] else ' (not calibrated - see README)'}.")
    print("You only need to run this script again after the scraped data, chunking or embedding model change.")


if __name__ == "__main__":
    main()
