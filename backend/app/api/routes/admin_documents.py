import asyncio
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_admin
from app.core.config import settings
from app.db.session import get_db
from app.models.document import DocumentStatus
from app.models.user import User
from app.schemas.document import DocumentOut
from app.services import documents as document_service
from app.workers.enqueue import enqueue_ingestion

router = APIRouter(prefix="/api/admin/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    data = await file.read(max_bytes + 1)  # one extra byte is enough to detect "too large"
    try:
        doc = await document_service.create_document(db, admin, file.filename or "", data)
    except document_service.UnsupportedType as e:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(e))
    except document_service.FileTooLarge as e:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(e))
    except document_service.InvalidFile as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e))
    except document_service.DuplicateDocument as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))

    # If the queue is down, the upload still succeeds and the sweeper picks it up later.
    await asyncio.to_thread(enqueue_ingestion, doc.id)
    return doc


@router.get("", response_model=list[DocumentOut])
async def list_documents(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    return await document_service.list_documents(db, limit, offset)


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: UUID,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    doc = await document_service.get_document(db, document_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return doc

@router.post(
    "/{document_id}/reindex",
    response_model=DocumentOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def reindex_document(
    document_id: UUID,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    doc = await document_service.get_document(db, document_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    if doc.status == DocumentStatus.processing:
        raise HTTPException(status.HTTP_409_CONFLICT, "Document is being processed")
    if not await asyncio.to_thread(enqueue_ingestion, doc.id, True):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Could not queue the job; try again")
    return doc  # still shows the current status; the worker changes it when it starts