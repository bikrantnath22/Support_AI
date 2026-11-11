import logging
import uuid

from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


def enqueue_ingestion(document_id: uuid.UUID, force: bool = False) -> bool:
    """Queue an ingestion job. Returns False, never raises, if the queue is unreachable."""
    try:
        celery_app.send_task("documents.ingest", args=[str(document_id), force])
        return True
    except Exception:
        logger.exception("Could not queue ingestion for document %s", document_id)
        return False