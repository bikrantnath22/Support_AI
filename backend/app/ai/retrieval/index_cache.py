"""Refresh the process-local BM25 index when ready documents change."""

from datetime import datetime
from threading import Lock

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ai.retrieval.hybrid import BM25Index
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk


_SESSION_FINGERPRINT_KEY = "supportai_ready_corpus_fingerprint"


class BM25IndexCache:
    """Cache a BM25 index and refresh it when the ready corpus changes."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._fingerprint: tuple[int, datetime | None] | None = None
        self._index: BM25Index | None = None

    def get(self, session: Session) -> BM25Index:
        """Return the current index, rebuilding it if the corpus changed."""
        count, latest_update = session.execute(
            select(
                func.count(DocumentChunk.id),
                func.max(Document.updated_at),
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == DocumentStatus.ready)
        ).one()

        fingerprint = (int(count or 0), latest_update)

        # The retrieval-result cache uses the same fingerprint. Store it on this
        # session so retrieval does not need to repeat the aggregate query.
        session.info[_SESSION_FINGERPRINT_KEY] = fingerprint

        with self._lock:
            if self._index is None or self._fingerprint != fingerprint:
                self._index = BM25Index.from_session(session)
                self._fingerprint = fingerprint

            return self._index


bm25_index_cache = BM25IndexCache()