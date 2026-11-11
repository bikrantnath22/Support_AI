"""Ingest one uploaded document: parse, chunk, embed, store in Postgres and Qdrant.

Synchronous on purpose: it runs in a Celery worker, never inside a web request.
Safe to run again: chunk ids are deterministic and old data is removed first.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone
from itertools import batched

from qdrant_client import QdrantClient
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from app.ai.ingestion.chunking import ChunkingConfig, chunk_sections
from app.ai.ingestion.embeddings import embed_passages
from app.ai.ingestion.parsers import NoTextFound, ParseError, parse_document
from app.ai.ingestion.vector_store import (
    ChunkPoint,
    CollectionMismatch,
    chunk_point_id,
    delete_document_points,
    ensure_collection,
    upsert_points,
)
from app.core.config import settings
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk

logger = logging.getLogger(__name__)


class DocumentNotFound(Exception):
    pass


class NotClaimable(Exception):
    """The document is not in a state that can be ingested (already running or done)."""

    def __init__(self, status: str):
        super().__init__(f"Document is {status}")
        self.status = status


def _claim(session: Session, document_id: uuid.UUID, force: bool) -> Document:
    """Lock the row and move it to 'processing'. A second worker gets NotClaimable."""
    doc = session.execute(
        select(Document).where(Document.id == document_id).with_for_update()
    ).scalar_one_or_none()
    if doc is None:
        session.rollback()
        raise DocumentNotFound(str(document_id))

    allowed = {DocumentStatus.uploaded, DocumentStatus.failed}
    if force:
        allowed.add(DocumentStatus.ready)
    if doc.status not in allowed:
        status = doc.status.value
        session.rollback()
        raise NotClaimable(status)

    doc.status = DocumentStatus.processing
    doc.error_message = None
    session.commit()
    return doc


def _cleanup(session: Session, qdrant: QdrantClient, document_id: uuid.UUID) -> None:
    """Best effort: a failed document must not leave searchable chunks behind."""
    try:
        session.rollback()
        session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))
        session.commit()
    except Exception:
        session.rollback()
        logger.exception("Could not remove chunks of document %s from Postgres", document_id)
    try:
        delete_document_points(qdrant, document_id)
    except Exception:
        logger.exception("Could not remove points of document %s from Qdrant", document_id)


def _mark_failed(session: Session, document_id: uuid.UUID, message: str) -> None:
    session.rollback()
    session.execute(
        update(Document)
        .where(Document.id == document_id)
        .values(status=DocumentStatus.failed, error_message=message[:500], chunk_count=0)
    )
    session.commit()


def ingest_document(
    session: Session,
    qdrant: QdrantClient,
    document_id: uuid.UUID,
    config: ChunkingConfig | None = None,
    force: bool = False,
) -> DocumentStatus:
    """Returns 'ready' or 'failed'. Raises on transient errors so the caller can retry.

    Raises DocumentNotFound or NotClaimable when there is nothing to do.
    """
    config = config or ChunkingConfig()
    doc = _claim(session, document_id, force)
    doc_id, storage_path, file_type = doc.id, doc.storage_path, doc.file_type
    skipped: list[int] = []

    try:
        ensure_collection(qdrant)
        path = settings.UPLOAD_DIR / storage_path
        if not path.is_file():
            raise ParseError("The uploaded file is missing from storage")

        # Start clean, so a re-run can never leave stale or duplicate chunks.
        delete_document_points(qdrant, doc_id)
        session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc_id))
        session.commit()

        total = 0
        sections = parse_document(path, file_type, skipped_pages=skipped)
        for batch in batched(chunk_sections(sections, config), settings.EMBEDDING_BATCH_SIZE):
            vectors = embed_passages([c.text for c in batch])
            ids = [chunk_point_id(doc_id, c.index) for c in batch]
            session.add_all(
                DocumentChunk(
                    id=i,
                    document_id=doc_id,
                    chunk_index=c.index,
                    page_number=c.page_number,
                    heading=c.heading,
                    token_count=c.token_estimate,
                    content=c.text,
                )
                for i, c in zip(ids, batch)
            )
            session.flush()
            upsert_points(
                qdrant,
                [
                    ChunkPoint(
                        id=i,
                        vector=v,
                        document_id=doc_id,
                        chunk_index=c.index,
                        page_number=c.page_number,
                        heading=c.heading,
                    )
                    for i, v, c in zip(ids, vectors, batch)
                ],
            )
            total += len(batch)
            # Progress, and a heartbeat that keeps a slow job from looking dead.
            session.execute(
                update(Document).where(Document.id == doc_id).values(chunk_count=total)
            )
            session.commit()

        if total == 0:
            raise NoTextFound("No usable text found in the file")
    except (ParseError, CollectionMismatch) as e:  # permanent: retrying cannot help
        _cleanup(session, qdrant, doc_id)
        _mark_failed(session, doc_id, str(e))
        return DocumentStatus.failed
    except Exception as e:  # transient or unexpected: let the caller retry
        _cleanup(session, qdrant, doc_id)
        _mark_failed(session, doc_id, f"Ingestion failed: {type(e).__name__}")
        raise

    session.execute(
        update(Document)
        .where(Document.id == doc_id)
        .values(
            status=DocumentStatus.ready,
            chunk_count=total,
            error_message=None,
            ingest_config={
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
                "min_chunk_chars": config.min_chunk_chars,
                "embedding_model": settings.EMBEDDING_MODEL,
                "collection": settings.QDRANT_COLLECTION,
                "skipped_pages": skipped,
            },
        )
    )
    session.commit()
    return DocumentStatus.ready


def reset_stale_processing(session: Session, older_than: timedelta) -> list[uuid.UUID]:
    """Documents stuck in 'processing' (a worker died) go back to 'uploaded' so they can be re-queued."""
    cutoff = datetime.now(timezone.utc) - older_than
    ids = (
        session.execute(
            update(Document)
            .where(Document.status == DocumentStatus.processing, Document.updated_at < cutoff)
            .values(status=DocumentStatus.uploaded)
            .returning(Document.id)
        )
        .scalars()
        .all()
    )
    session.commit()
    return list(ids)