import wave
from io import BytesIO

import pytest

from src.embeddings import get_embedder
from src.knowledge import KnowledgeService
from src.llm import Generation
from src.storage import RecordNotFound, SQLiteMetadataStore


def test_uploads_are_indexed_and_search_stays_inside_the_selected_collection(tmp_path):
    metadata = SQLiteMetadataStore(tmp_path / "metadata.sqlite3")
    service = KnowledgeService(
        metadata_store=metadata,
        embedder=get_embedder("hashing"),
        vector_path=tmp_path / "vectors",
        document_path=tmp_path / "documents",
    )
    papers = service.create_collection("alice", "Papers")
    notes = service.create_collection("alice", "Notes")

    document = service.ingest(
        "alice", papers.id, "retrieval.txt",
        b"Dense retrieval compares a query with document embeddings. BM25 ranks exact keyword matches.",
    )
    bm25_document = service.ingest(
        "alice", papers.id, "bm25.txt",
        b"BM25 ranks exact keyword matches using term frequency and document length.",
    )
    csv_document = service.ingest(
        "alice", papers.id, "retrieval.csv",
        b"method,description\nBM25,Keyword retrieval ranks exact terms and term frequency.\n",
    )
    service.ingest("alice", notes.id, "unrelated.txt", b"A recipe uses flour, water, salt, and yeast.")

    result = service.search("alice", papers.id, "How does dense retrieval use embeddings?", top_k=3)
    assert document.index_status == "indexed"
    assert document.storage_uri
    assert result.hits
    assert all(hit.metadata["collection_id"] == papers.id for hit in result.hits)
    assert result.hits[0].metadata["source_name"] == "retrieval.txt"

    restricted = service.search(
        "alice", papers.id, "How does BM25 use term frequency?", document_ids=[bm25_document.id],
    )
    assert restricted.hits
    assert all(hit.doc_id == bm25_document.id for hit in restricted.hits)

    type_filtered = service.search(
        "alice", papers.id, "BM25 keyword retrieval", source_types=["csv"],
    )
    assert type_filtered.hits
    assert all(hit.doc_id == csv_document.id for hit in type_filtered.hits)

    with pytest.raises(ValueError, match="No indexed documents match"):
        service.search(
            "alice", papers.id, "BM25 keyword retrieval",
            document_ids=[bm25_document.id], source_types=["csv"],
        )

    try:
        service.search("bob", papers.id, "dense retrieval")
    except RecordNotFound as error:
        assert "Collection not found" in str(error)
    else:
        raise AssertionError("A different owner must not retrieve this collection.")

    with pytest.raises(RecordNotFound, match="Document not found"):
        service.delete_document("bob", document.id)

    duplicate = service.ingest(
        "alice", notes.id, "retrieval-copy.txt",
        b"Dense retrieval compares a query with document embeddings. BM25 ranks exact keyword matches.",
    )
    shared_path = tmp_path / "documents" / document.storage_uri
    assert duplicate.storage_uri == document.storage_uri
    assert shared_path.is_file()

    service.delete_document("alice", document.id)
    assert shared_path.is_file()  # The other collection still references this original.
    remaining = service.search("alice", papers.id, "BM25 term frequency")
    assert remaining.hits
    assert bm25_document.id in {hit.doc_id for hit in remaining.hits}
    assert all(hit.doc_id != document.id for hit in remaining.hits)

    service.delete_document("alice", duplicate.id)
    assert not shared_path.exists()


def test_collection_answers_use_the_configured_refusal_and_verified_citations(tmp_path):
    class FixedGenerator:
        def generate(self, prompt):
            assert "I cannot answer this from the selected knowledge collection." in prompt
            return Generation("Dense retrieval compares a query with document embeddings [1].", "test-model", 2, 1)

    service = KnowledgeService(
        metadata_store=SQLiteMetadataStore(tmp_path / "metadata.sqlite3"),
        embedder=get_embedder("hashing"),
        generator=FixedGenerator(),
        vector_path=tmp_path / "vectors",
        document_path=tmp_path / "documents",
    )
    collection = service.create_collection("alice", "Papers")
    service.ingest(
        "alice", collection.id, "retrieval.txt",
        b"Dense retrieval compares a query with document embeddings. BM25 ranks exact keyword matches.",
    )

    result = service.answer("alice", collection.id, "How does dense retrieval compare a query?")

    assert result["status"] == "generated"
    assert result["checks"]["cited"] == [1]
    assert result["sources"][0]["cited"] is True
    assert result["threshold_calibrated"] is False


def test_audio_transcript_uses_the_shared_collection_index_and_keeps_original_wav(tmp_path):
    wav = BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8_000)
        audio.writeframes(b"\0\0" * 8_000)
    payload = wav.getvalue()
    service = KnowledgeService(
        metadata_store=SQLiteMetadataStore(tmp_path / "metadata.sqlite3"),
        embedder=get_embedder("hashing"),
        vector_path=tmp_path / "vectors",
        document_path=tmp_path / "documents",
    )
    collection = service.create_collection("alice", "Recordings")

    document = service.ingest_extracted_text(
        "alice",
        collection.id,
        "research-meeting.wav",
        payload,
        "Dense retrieval compares query and document embeddings. BM25 ranks exact terms.",
        source_type="audio_transcript",
        metadata={"duration_seconds": 1.0, "detected_language": "English"},
    )

    result = service.search("alice", collection.id, "How does BM25 rank exact terms?")
    stored_wav = tmp_path / "documents" / document.storage_uri
    assert document.source_type == "audio_transcript"
    assert document.index_status == "indexed"
    assert document.metadata["detected_language"] == "English"
    assert document.metadata["character_count"] > 0
    assert stored_wav.read_bytes() == payload
    assert result.hits
    assert result.hits[0].metadata["source_name"] == "research-meeting.wav"


def test_extracted_audio_text_cannot_register_non_wav_payload(tmp_path):
    service = KnowledgeService(
        metadata_store=SQLiteMetadataStore(tmp_path / "metadata.sqlite3"),
        embedder=get_embedder("hashing"),
        vector_path=tmp_path / "vectors",
        document_path=tmp_path / "documents",
    )
    collection = service.create_collection("alice", "Recordings")

    with pytest.raises(ValueError, match="RIFF/WAVE"):
        service.ingest_extracted_text(
            "alice", collection.id, "fake.wav", b"not an audio file" * 3, "A transcript.",
            source_type="audio_transcript",
        )


def test_video_analysis_uses_shared_collection_index_and_keeps_original_clip(tmp_path):
    payload = b"\x00\x00\x00\x18ftypisom\x00\x00"
    service = KnowledgeService(
        metadata_store=SQLiteMetadataStore(tmp_path / "metadata.sqlite3"),
        embedder=get_embedder("hashing"),
        vector_path=tmp_path / "vectors",
        document_path=tmp_path / "documents",
    )
    collection = service.create_collection("alice", "Video notes")

    document = service.ingest_extracted_text(
        "alice",
        collection.id,
        "solar-demo.mp4",
        payload,
        "A presenter explains a photovoltaic cell. The scene shows a solar panel diagram.",
        source_type="video_analysis",
        metadata={"language": "English", "scene_count": 1, "frame_timestamps": ["00:02"]},
    )

    result = service.search("alice", collection.id, "How does a photovoltaic cell work?")
    stored_video = tmp_path / "documents" / document.storage_uri
    assert document.source_type == "video_analysis"
    assert document.index_status == "indexed"
    assert document.metadata["scene_count"] == 1
    assert document.metadata["frame_timestamps"] == ["00:02"]
    assert stored_video.read_bytes() == payload
    assert result.hits
    assert result.hits[0].metadata["source_name"] == "solar-demo.mp4"


def test_video_analysis_rejects_mismatched_original_file(tmp_path):
    service = KnowledgeService(
        metadata_store=SQLiteMetadataStore(tmp_path / "metadata.sqlite3"),
        embedder=get_embedder("hashing"),
        vector_path=tmp_path / "vectors",
        document_path=tmp_path / "documents",
    )
    collection = service.create_collection("alice", "Video notes")
    with pytest.raises(ValueError, match="do not match"):
        service.ingest_extracted_text(
            "alice", collection.id, "fake.mp4", b"not a video file", "A transcript.",
            source_type="video_analysis",
        )
