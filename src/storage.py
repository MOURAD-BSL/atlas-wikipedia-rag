"""Owner-scoped metadata persistence for Atlas knowledge collections.

Document text and vectors remain in their source files and Chroma for now. This
module stores collection ownership, document/source metadata, and interaction
events so ingestion, retrieval, agents, and recommendations can share one
metadata contract without depending on Streamlit or a particular SQL server.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Protocol
from uuid import uuid4

from .config import METADATA_DB_PATH

_SCHEMA_VERSION = 2
_SHA256 = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)


@dataclass(frozen=True)
class KnowledgeCollection:
    """A named, owner-scoped group of knowledge sources."""

    id: str
    owner_id: str
    name: str
    description: str
    created_at: str


@dataclass(frozen=True)
class KnowledgeDocument:
    """Metadata for one ingested source; source content is stored separately."""

    id: str
    owner_id: str
    collection_id: str
    source_name: str
    source_type: str
    content_sha256: str
    title: str
    storage_uri: str | None
    metadata: dict[str, Any]
    index_status: str
    index_error: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class UserInteraction:
    """A minimal, owner-scoped event for agent history and future personalization."""

    id: int
    owner_id: str
    collection_id: str | None
    event_type: str
    target_id: str | None
    payload: dict[str, Any]
    created_at: str


class MetadataStore(Protocol):
    """Storage interface used by platform services instead of SQLite directly."""

    def create_collection(self, owner_id: str, name: str, description: str = "") -> KnowledgeCollection: ...

    def list_collections(self, owner_id: str) -> list[KnowledgeCollection]: ...

    def get_collection(self, owner_id: str, collection_id: str) -> KnowledgeCollection: ...

    def register_document(
        self,
        owner_id: str,
        collection_id: str,
        source_name: str,
        source_type: str,
        content_sha256: str,
        title: str,
        metadata: dict[str, Any] | None = None,
        storage_uri: str | None = None,
    ) -> KnowledgeDocument: ...

    def get_document(self, owner_id: str, document_id: str) -> KnowledgeDocument: ...

    def delete_document(self, owner_id: str, document_id: str) -> KnowledgeDocument: ...

    def set_document_index_status(
        self, owner_id: str, document_id: str, status: str, error: str | None = None,
    ) -> KnowledgeDocument: ...

    def list_documents(self, owner_id: str, collection_id: str | None = None) -> list[KnowledgeDocument]: ...

    def record_interaction(
        self,
        owner_id: str,
        event_type: str,
        target_id: str | None = None,
        collection_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> UserInteraction: ...

    def list_interactions(self, owner_id: str, limit: int = 100) -> list[UserInteraction]: ...

    def clear_interactions(self, owner_id: str, event_type: str | None = None) -> int: ...


class RecordNotFound(LookupError):
    """Raised when a record is missing or belongs to another owner."""


def _required_text(value: str, field: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} cannot be empty.")
    if len(cleaned) > max_length:
        raise ValueError(f"{field} cannot exceed {max_length} characters.")
    return cleaned


def _json_object(value: dict[str, Any] | None, field: str) -> str:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object.")
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must contain JSON-compatible values.") from error


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SQLiteMetadataStore:
    """SQLite implementation with explicit owner scoping and versioned migrations.

    The caller must supply the authenticated owner identifier on every method.
    This is an isolation boundary in the repository API; it does not provide
    authentication by itself. Events are recorded only through explicit calls,
    and callers can clear one owner's event history.
    """

    def __init__(self, path: str | Path | None = None, timeout_seconds: float = 5.0) -> None:
        self.path = Path(path or METADATA_DB_PATH).expanduser()
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self.timeout_seconds = timeout_seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=self.timeout_seconds)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            row = connection.execute("SELECT MAX(version) AS version FROM schema_migrations").fetchone()
            current_version = int(row["version"] or 0)
            if current_version > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"Metadata database schema version {current_version} is newer than this Atlas version supports."
                )
            if current_version < 1:
                statements = (
                    """CREATE TABLE collections (
                        id TEXT PRIMARY KEY,
                        owner_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        description TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        UNIQUE (owner_id, name),
                        UNIQUE (id, owner_id)
                    )""",
                    """CREATE TABLE documents (
                        id TEXT PRIMARY KEY,
                        owner_id TEXT NOT NULL,
                        collection_id TEXT NOT NULL,
                        source_name TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        title TEXT NOT NULL,
                        storage_uri TEXT,
                        metadata_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE (owner_id, collection_id, content_sha256),
                        FOREIGN KEY (collection_id, owner_id)
                            REFERENCES collections (id, owner_id) ON DELETE CASCADE
                    )""",
                    """CREATE TABLE interactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        owner_id TEXT NOT NULL,
                        collection_id TEXT,
                        event_type TEXT NOT NULL,
                        target_id TEXT,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (collection_id, owner_id)
                            REFERENCES collections (id, owner_id) ON DELETE CASCADE
                    )""",
                    "CREATE INDEX documents_owner_collection ON documents(owner_id, collection_id, updated_at)",
                    "CREATE INDEX interactions_owner_recent ON interactions(owner_id, id DESC)",
                )
                for statement in statements:
                    connection.execute(statement)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (1, _now()),
                )
            if current_version < 2:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN index_status TEXT NOT NULL DEFAULT 'pending' "
                    "CHECK(index_status IN ('pending', 'indexed', 'failed'))"
                )
                connection.execute("ALTER TABLE documents ADD COLUMN index_error TEXT")
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (2, _now()),
                )

    @staticmethod
    def _collection(row: sqlite3.Row) -> KnowledgeCollection:
        return KnowledgeCollection(
            id=row["id"], owner_id=row["owner_id"], name=row["name"],
            description=row["description"], created_at=row["created_at"],
        )

    @staticmethod
    def _document(row: sqlite3.Row) -> KnowledgeDocument:
        try:
            metadata = json.loads(row["metadata_json"])
        except (TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Document metadata is invalid for record {row['id']}.") from error
        return KnowledgeDocument(
            id=row["id"], owner_id=row["owner_id"], collection_id=row["collection_id"],
            source_name=row["source_name"], source_type=row["source_type"],
            content_sha256=row["content_sha256"], title=row["title"], storage_uri=row["storage_uri"],
            metadata=metadata, index_status=row["index_status"], index_error=row["index_error"],
            created_at=row["created_at"], updated_at=row["updated_at"],
        )

    @staticmethod
    def _interaction(row: sqlite3.Row) -> UserInteraction:
        try:
            payload = json.loads(row["payload_json"])
        except (TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Interaction payload is invalid for record {row['id']}.") from error
        return UserInteraction(
            id=int(row["id"]), owner_id=row["owner_id"], collection_id=row["collection_id"],
            event_type=row["event_type"], target_id=row["target_id"], payload=payload,
            created_at=row["created_at"],
        )

    def create_collection(self, owner_id: str, name: str, description: str = "") -> KnowledgeCollection:
        owner_id = _required_text(owner_id, "owner_id", 255)
        name = _required_text(name, "name", 120)
        if not isinstance(description, str):
            raise ValueError("description must be text.")
        description = description.strip()
        if len(description) > 1000:
            raise ValueError("description cannot exceed 1000 characters.")
        record_id, created_at = uuid4().hex, _now()
        try:
            with self._connection() as connection:
                connection.execute(
                    "INSERT INTO collections(id, owner_id, name, description, created_at) VALUES (?, ?, ?, ?, ?)",
                    (record_id, owner_id, name, description, created_at),
                )
        except sqlite3.IntegrityError as error:
            if "UNIQUE constraint failed" in str(error):
                raise ValueError("A collection with this name already exists for this owner.") from error
            raise
        return KnowledgeCollection(record_id, owner_id, name, description, created_at)

    def list_collections(self, owner_id: str) -> list[KnowledgeCollection]:
        owner_id = _required_text(owner_id, "owner_id", 255)
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM collections WHERE owner_id = ? ORDER BY created_at, name", (owner_id,),
            ).fetchall()
        return [self._collection(row) for row in rows]

    def get_collection(self, owner_id: str, collection_id: str) -> KnowledgeCollection:
        owner_id = _required_text(owner_id, "owner_id", 255)
        collection_id = _required_text(collection_id, "collection_id", 64)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM collections WHERE id = ? AND owner_id = ?", (collection_id, owner_id),
            ).fetchone()
        if row is None:
            raise RecordNotFound("Collection not found.")
        return self._collection(row)

    def register_document(
        self,
        owner_id: str,
        collection_id: str,
        source_name: str,
        source_type: str,
        content_sha256: str,
        title: str,
        metadata: dict[str, Any] | None = None,
        storage_uri: str | None = None,
    ) -> KnowledgeDocument:
        owner_id = _required_text(owner_id, "owner_id", 255)
        collection_id = _required_text(collection_id, "collection_id", 64)
        source_name = _required_text(source_name, "source_name", 255)
        source_type = _required_text(source_type, "source_type", 64)
        content_sha256 = _required_text(content_sha256, "content_sha256", 64).lower()
        if not _SHA256.fullmatch(content_sha256):
            raise ValueError("content_sha256 must be a 64-character SHA-256 hex digest.")
        title = _required_text(title, "title", 500)
        if storage_uri is not None:
            storage_uri = _required_text(storage_uri, "storage_uri", 2048)
        metadata_json = _json_object(metadata, "metadata")
        now = _now()
        record_id = uuid4().hex
        with self._connection() as connection:
            collection = connection.execute(
                "SELECT 1 FROM collections WHERE id = ? AND owner_id = ?", (collection_id, owner_id),
            ).fetchone()
            if collection is None:
                raise RecordNotFound("Collection not found.")
            connection.execute(
                """INSERT INTO documents(
                    id, owner_id, collection_id, source_name, source_type, content_sha256,
                    title, storage_uri, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(owner_id, collection_id, content_sha256) DO UPDATE SET
                    source_name = excluded.source_name,
                    source_type = excluded.source_type,
                    title = excluded.title,
                    storage_uri = excluded.storage_uri,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at""",
                (record_id, owner_id, collection_id, source_name, source_type, content_sha256,
                 title, storage_uri, metadata_json, now, now),
            )
            row = connection.execute(
                "SELECT * FROM documents WHERE owner_id = ? AND collection_id = ? AND content_sha256 = ?",
                (owner_id, collection_id, content_sha256),
            ).fetchone()
        return self._document(row)

    def get_document(self, owner_id: str, document_id: str) -> KnowledgeDocument:
        owner_id = _required_text(owner_id, "owner_id", 255)
        document_id = _required_text(document_id, "document_id", 64)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ? AND owner_id = ?", (document_id, owner_id),
            ).fetchone()
        if row is None:
            raise RecordNotFound("Document not found.")
        return self._document(row)

    def delete_document(self, owner_id: str, document_id: str) -> KnowledgeDocument:
        """Delete one source record only when its ID belongs to the supplied owner."""
        owner_id = _required_text(owner_id, "owner_id", 255)
        document_id = _required_text(document_id, "document_id", 64)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ? AND owner_id = ?", (document_id, owner_id),
            ).fetchone()
            if row is None:
                raise RecordNotFound("Document not found.")
            record = self._document(row)
            connection.execute("DELETE FROM documents WHERE id = ? AND owner_id = ?", (document_id, owner_id))
        return record

    def set_document_index_status(
        self, owner_id: str, document_id: str, status: str, error: str | None = None,
    ) -> KnowledgeDocument:
        owner_id = _required_text(owner_id, "owner_id", 255)
        document_id = _required_text(document_id, "document_id", 64)
        if status not in {"pending", "indexed", "failed"}:
            raise ValueError("status must be pending, indexed, or failed.")
        if status == "indexed":
            error = None
        elif error is not None:
            if not isinstance(error, str):
                raise ValueError("error must be text.")
            error = error.strip()[:500] or None
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE documents SET index_status = ?, index_error = ?, updated_at = ? "
                "WHERE id = ? AND owner_id = ?",
                (status, error, _now(), document_id, owner_id),
            )
            if cursor.rowcount != 1:
                raise RecordNotFound("Document not found.")
            row = connection.execute("SELECT * FROM documents WHERE id = ? AND owner_id = ?",
                                     (document_id, owner_id)).fetchone()
        return self._document(row)

    def list_documents(self, owner_id: str, collection_id: str | None = None) -> list[KnowledgeDocument]:
        owner_id = _required_text(owner_id, "owner_id", 255)
        with self._connection() as connection:
            if collection_id is None:
                rows = connection.execute(
                    "SELECT * FROM documents WHERE owner_id = ? ORDER BY updated_at DESC, id",
                    (owner_id,),
                ).fetchall()
            else:
                collection_id = _required_text(collection_id, "collection_id", 64)
                rows = connection.execute(
                    "SELECT * FROM documents WHERE owner_id = ? AND collection_id = ? ORDER BY updated_at DESC, id",
                    (owner_id, collection_id),
                ).fetchall()
        return [self._document(row) for row in rows]

    def record_interaction(
        self,
        owner_id: str,
        event_type: str,
        target_id: str | None = None,
        collection_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> UserInteraction:
        owner_id = _required_text(owner_id, "owner_id", 255)
        event_type = _required_text(event_type, "event_type", 64)
        if target_id is not None:
            target_id = _required_text(target_id, "target_id", 255)
        if collection_id is not None:
            collection_id = _required_text(collection_id, "collection_id", 64)
        payload_json = _json_object(payload, "payload")
        created_at = _now()
        with self._connection() as connection:
            if collection_id is not None:
                collection = connection.execute(
                    "SELECT 1 FROM collections WHERE id = ? AND owner_id = ?", (collection_id, owner_id),
                ).fetchone()
                if collection is None:
                    raise RecordNotFound("Collection not found.")
            cursor = connection.execute(
                """INSERT INTO interactions(owner_id, collection_id, event_type, target_id, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (owner_id, collection_id, event_type, target_id, payload_json, created_at),
            )
            row = connection.execute("SELECT * FROM interactions WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return self._interaction(row)

    def list_interactions(self, owner_id: str, limit: int = 100) -> list[UserInteraction]:
        owner_id = _required_text(owner_id, "owner_id", 255)
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("limit must be an integer between 1 and 1000.")
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM interactions WHERE owner_id = ? ORDER BY id DESC LIMIT ?",
                (owner_id, limit),
            ).fetchall()
        return [self._interaction(row) for row in rows]

    def clear_interactions(self, owner_id: str, event_type: str | None = None) -> int:
        """Delete one owner's event history, optionally limited to a single event type."""
        owner_id = _required_text(owner_id, "owner_id", 255)
        if event_type is not None:
            event_type = _required_text(event_type, "event_type", 64)
        with self._connection() as connection:
            if event_type is None:
                cursor = connection.execute("DELETE FROM interactions WHERE owner_id = ?", (owner_id,))
            else:
                cursor = connection.execute(
                    "DELETE FROM interactions WHERE owner_id = ? AND event_type = ?", (owner_id, event_type),
                )
        return max(0, int(cursor.rowcount))
