import asyncio
import hashlib
import uuid
from pathlib import PurePosixPath

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.document import Document
from app.models.user import User

ALLOWED_TYPES = {"pdf", "txt", "docx", "md"}
MAGIC_BYTES = {"pdf": b"%PDF-", "docx": b"PK\x03\x04"}


class UnsupportedType(Exception):
    pass


class FileTooLarge(Exception):
    pass


class InvalidFile(Exception):
    pass


class DuplicateDocument(Exception):
    def __init__(self, document_id: uuid.UUID):
        super().__init__(f"Document already uploaded (id {document_id})")
        self.document_id = document_id


def clean_filename(raw: str) -> str:
    """Keep only the last path component, whether the client used / or \\."""
    return PurePosixPath(raw.replace("\\", "/")).name.strip()


def file_extension(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def validate_upload(name: str, data: bytes) -> str:
    """Returns the file extension, or raises one of the errors above."""
    ext = file_extension(name)
    if ext not in ALLOWED_TYPES:
        raise UnsupportedType(f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_TYPES))}")
    if not data:
        raise InvalidFile("File is empty")
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise FileTooLarge(f"File exceeds {settings.MAX_UPLOAD_MB} MB")

    magic = MAGIC_BYTES.get(ext)
    if magic is not None:
        if not data.startswith(magic):
            raise InvalidFile(f"File content does not look like a .{ext} file")
    else:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise InvalidFile("Text files must be UTF-8 encoded")
    return ext


async def create_document(
    db: AsyncSession, admin: User, raw_filename: str, data: bytes
) -> Document:
    name = clean_filename(raw_filename)
    ext = validate_upload(name, data)
    digest = hashlib.sha256(data).hexdigest()

    existing = await db.execute(select(Document.id).where(Document.content_hash == digest))
    existing_id = existing.scalar_one_or_none()
    if existing_id is not None:
        raise DuplicateDocument(existing_id)

    doc_id = uuid.uuid4()
    stored_name = f"{doc_id}.{ext}"
    root = settings.UPLOAD_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = root / stored_name
    await asyncio.to_thread(path.write_bytes, data)

    doc = Document(
        id=doc_id,
        uploaded_by=admin.id,
        filename=name[:255],
        file_type=ext,
        size_bytes=len(data),
        content_hash=digest,
        storage_path=stored_name,
    )
    db.add(doc)
    try:
        await db.commit()
    except IntegrityError:
        # two identical uploads raced past the check above; the unique constraint caught it
        await db.rollback()
        path.unlink(missing_ok=True)
        winner = await db.execute(select(Document.id).where(Document.content_hash == digest))
        raise DuplicateDocument(winner.scalar_one())
    except Exception:
        await db.rollback()
        path.unlink(missing_ok=True)
        raise
    await db.refresh(doc)
    return doc


async def list_documents(db: AsyncSession, limit: int = 20, offset: int = 0) -> list[Document]:
    q = (
        select(Document)
        .order_by(Document.created_at.desc(), Document.id)
        .limit(limit)
        .offset(offset)
    )
    return list((await db.execute(q)).scalars().all())


async def get_document(db: AsyncSession, document_id: uuid.UUID) -> Document | None:
    return await db.get(Document, document_id)