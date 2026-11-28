import hashlib
import sqlite3

import pytest

from src.storage import RecordNotFound, SQLiteMetadataStore


@pytest.fixture()
def store(tmp_path):
    return SQLiteMetadataStore(tmp_path / "atlas_metadata.sqlite3")


def test_collections_are_scoped_to_the_owner_and_names_are_unique(store):
    first = store.create_collection("user-a", "Research", "Paper notes")
    second = store.create_collection("user-b", "Research")

    assert first.id != second.id
    assert [item.id for item in store.list_collections("user-a")] == [first.id]
    assert [item.id for item in store.list_collections("user-b")] == [second.id]
    with pytest.raises(ValueError, match="already exists"):
        store.create_collection("user-a", "Research")


def test_document_registration_is_idempotent_and_metadata_is_persisted(store):
    collection = store.create_collection("user-a", "Papers")
    digest = hashlib.sha256(b"paper text").hexdigest()
    original = store.register_document(
        "user-a", collection.id, "paper.txt", "text", digest, "Paper",
        metadata={"authors": ["A. Researcher"], "pages": 8},
    )
    updated = store.register_document(
        "user-a", collection.id, "paper-v2.txt", "text", digest, "Paper revision",
        metadata={"authors": ["A. Researcher"], "pages": 9},
    )

    assert updated.id == original.id
    assert updated.created_at == original.created_at
    assert updated.source_name == "paper-v2.txt"
    assert updated.title == "Paper revision"
    assert updated.metadata["pages"] == 9
    assert store.get_document("user-a", original.id) == updated
    assert store.list_documents("user-a", collection.id) == [updated]


def test_documents_cannot_be_read_or_registered_across_owners(store):
    alice = store.create_collection("alice", "Private")
    bob = store.create_collection("bob", "Private")
    digest = hashlib.sha256(b"secret document").hexdigest()
    document = store.register_document("alice", alice.id, "secret.md", "markdown", digest, "Secret")

    assert store.list_documents("bob") == []
    with pytest.raises(RecordNotFound, match="Document not found"):
        store.get_document("bob", document.id)
    with pytest.raises(RecordNotFound, match="Collection not found"):
        store.register_document("bob", alice.id, "other.md", "markdown", digest, "Other")
    with pytest.raises(RecordNotFound, match="Collection not found"):
        store.register_document("alice", bob.id, "other.md", "markdown", digest, "Other")


def test_document_deletion_is_owner_scoped_and_returns_the_deleted_record(store):
    collection = store.create_collection("alice", "Private")
    digest = hashlib.sha256(b"delete me").hexdigest()
    document = store.register_document("alice", collection.id, "delete.txt", "text", digest, "Delete")

    with pytest.raises(RecordNotFound, match="Document not found"):
        store.delete_document("bob", document.id)
    assert store.delete_document("alice", document.id) == document
    assert store.list_documents("alice") == []
    with pytest.raises(RecordNotFound, match="Document not found"):
        store.get_document("alice", document.id)


def test_interactions_are_scoped_and_return_newest_first(store):
    collection = store.create_collection("alice", "Learning")
    first = store.record_interaction("alice", "document_opened", "doc-1", collection.id, {"surface": "library"})
    second = store.record_interaction("alice", "query_submitted", payload={"query": "vector search"})
    store.record_interaction("bob", "query_submitted", payload={"query": "private"})

    events = store.list_interactions("alice")
    assert [event.id for event in events] == [second.id, first.id]
    assert events[0].payload == {"query": "vector search"}
    assert events[1].collection_id == collection.id
    assert store.list_interactions("bob")[0].payload == {"query": "private"}


def test_clearing_interactions_only_removes_the_selected_owners_history(store):
    store.record_interaction("alice", "query_submitted", payload={"query": "remove me"})
    store.record_interaction("bob", "query_submitted", payload={"query": "keep me"})

    assert store.clear_interactions("alice") == 1
    assert store.list_interactions("alice") == []
    assert store.list_interactions("bob")[0].payload == {"query": "keep me"}


def test_store_validates_hashes_payloads_and_limits(store):
    collection = store.create_collection("alice", "Research")
    with pytest.raises(ValueError, match="SHA-256"):
        store.register_document("alice", collection.id, "a.txt", "text", "not-a-hash", "A")
    with pytest.raises(ValueError, match="JSON-compatible"):
        store.record_interaction("alice", "query", payload={"score": float("nan")})
    with pytest.raises(ValueError, match="between 1 and 1000"):
        store.list_interactions("alice", limit=1001)


def test_interactions_can_be_cleared_by_type_without_removing_other_events(store):
    store.record_interaction("alice", "recommendation_profile", target_id="active", payload={"topics": ["vision"]})
    store.record_interaction("alice", "agent_execution", target_id="run-1", payload={"status": "generated"})

    assert store.clear_interactions("alice", event_type="recommendation_profile") == 1
    remaining = store.list_interactions("alice")
    assert [event.event_type for event in remaining] == ["agent_execution"]


def test_schema_migration_is_repeatable_and_data_survives_reopen(tmp_path):
    path = tmp_path / "atlas_metadata.sqlite3"
    created = SQLiteMetadataStore(path).create_collection("alice", "Persistent")
    reopened = SQLiteMetadataStore(path)

    assert reopened.list_collections("alice") == [created]


def test_existing_v1_database_migrates_document_index_status(tmp_path):
    path = tmp_path / "v1.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1, '2026-11-26T00:00:00+00:00');
        CREATE TABLE collections (
            id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
            UNIQUE(owner_id, name), UNIQUE(id, owner_id)
        );
        CREATE TABLE documents (
            id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, collection_id TEXT NOT NULL,
            source_name TEXT NOT NULL, source_type TEXT NOT NULL, content_sha256 TEXT NOT NULL,
            title TEXT NOT NULL, storage_uri TEXT, metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            UNIQUE(owner_id, collection_id, content_sha256),
            FOREIGN KEY(collection_id, owner_id) REFERENCES collections(id, owner_id) ON DELETE CASCADE
        );
        CREATE TABLE interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, owner_id TEXT NOT NULL, collection_id TEXT,
            event_type TEXT NOT NULL, target_id TEXT, payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
            FOREIGN KEY(collection_id, owner_id) REFERENCES collections(id, owner_id) ON DELETE CASCADE
        );
        INSERT INTO collections VALUES ('collection-1', 'alice', 'Papers', '', '2026-11-26T00:00:00+00:00');
        INSERT INTO documents VALUES (
            'document-1', 'alice', 'collection-1', 'paper.txt', 'text',
            'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            'Paper', NULL, '{}', '2026-11-26T00:00:00+00:00', '2026-11-26T00:00:00+00:00'
        );
        """
    )
    connection.close()

    migrated = SQLiteMetadataStore(path)

    record = migrated.get_document("alice", "document-1")
    assert record.index_status == "pending"
    assert record.index_error is None
