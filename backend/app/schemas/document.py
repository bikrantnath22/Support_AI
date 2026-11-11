from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.document import DocumentStatus


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    file_type: str
    size_bytes: int
    status: DocumentStatus
    error_message: str | None
    chunk_count: int
    uploaded_by: UUID
    created_at: datetime
    updated_at: datetime