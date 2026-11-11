import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.ai.ingestion.pipeline import (
    DocumentNotFound,
    NotClaimable,
    ingest_document,
    reset_stale_processing,
)
from app.ai.ingestion.vector_store import get_client
from app.core.config import settings
from app.db.sync_session import SyncSessionLocal
from app.models.document import Document, DocumentStatus
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="documents.ingest", max_retries=3)
def ingest_document_task(self, document_id: str, force: bool = False) -> str:
    doc_id = uuid.UUID(document_id)
    try:
        with SyncSessionLocal() as session:
            status = ingest_document(session, get_client(), doc_id, force=force)
    except (DocumentNotFound, NotClaimable) as e:
        logger.info("Skipping ingestion of %s: %s", document_id, e)
        return f"skipped: {e}"
    except Exception as exc:
        # The pipeline has already cleaned up and marked the document failed.
        # Retrying works because a failed document can be claimed again.
        raise self.retry(exc=exc, countdown=min(30 * 2**self.request.retries, 600))
    logger.info("Ingested document %s: %s", document_id, status.value)
    return status.value


@celery_app.task(name="documents.recover_stuck")
def recover_stuck_documents() -> dict[str, int]:
    """Re-queue work that got lost: crashed workers, and uploads whose queue message was lost."""
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=settings.INGEST_REQUEUE_AFTER_MINUTES)
    with SyncSessionLocal() as session:
        reset = reset_stale_processing(
            session, timedelta(minutes=settings.INGEST_STALE_MINUTES)
        )
        waiting = (
            session.execute(
                select(Document.id).where(
                    Document.status == DocumentStatus.uploaded, Document.updated_at < cutoff
                )
            )
            .scalars()
            .all()
        )
    ids = set(reset) | set(waiting)
    for doc_id in ids:
        ingest_document_task.delay(str(doc_id))  # a duplicate is harmless: only one worker can claim it
    return {"reset": len(reset), "requeued": len(ids)}