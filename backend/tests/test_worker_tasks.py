import hashlib
import uuid
from types import SimpleNamespace

import pytest
import pytest_asyncio
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.models.document import Document, DocumentStatus
from app.models.user import User
from app.workers import tasks

POLICY_MD = (
    "# Refund Policy\n\n"
    "Refunds are available within 30 days of purchase for annual plans.\n"
    "Monthly plans can be cancelled at any time.\n"
)


@pytest.fixture(autouse=True)
def upload_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    return tmp_path


@pytest_asyncio.fixture
async def sync_engine(engine):
    eng = create_engine(
        settings.sync_database_url.set(database="supportai_test"), poolclass=NullPool
    )
    yield eng
    eng.dispose()


@pytest_asyncio.fixture
async def session(sync_engine):
    with Session(sync_engine, expire_on_commit=False) as s:
        yield s


@pytest.fixture
def qdrant():
    return QdrantClient(":memory:")


@pytest.fixture
def worker(monkeypatch, sync_engine, qdrant):
    """Point the tasks at the test database and an in-memory Qdrant."""
    monkeypatch.setattr(
        tasks, "SyncSessionLocal", lambda: Session(sync_engine, expire_on_commit=False)
    )
    monkeypatch.setattr(tasks, "get_client", lambda: qdrant)


def make_document(session, upload_dir, name, content, status=DocumentStatus.uploaded) -> Document:
    user = User(email=f"{uuid.uuid4()}@test.com", hashed_password="x")
    session.add(user)
    session.flush()
    doc_id = uuid.uuid4()
    ext = name.rsplit(".", 1)[1]
    stored = f"{doc_id}.{ext}"
    (upload_dir / stored).write_bytes(content)
    doc = Document(
        id=doc_id,
        uploaded_by=user.id,
        filename=name,
        file_type=ext,
        size_bytes=len(content),
        content_hash=hashlib.sha256(content).hexdigest(),
        storage_path=stored,
        status=status,
    )
    session.add(doc)
    session.commit()
    return doc


def fresh(session, doc_id) -> Document:
    session.expire_all()
    return session.get(Document, doc_id)


async def test_task_ingests_an_uploaded_document(worker, session, upload_dir):
    doc = make_document(session, upload_dir, "policy.md", POLICY_MD.encode())
    result = tasks.ingest_document_task.apply(args=[str(doc.id), False])
    assert result.get() == "ready"
    d = fresh(session, doc.id)
    assert d.status == DocumentStatus.ready
    assert d.chunk_count >= 1


async def test_task_skips_a_document_that_is_not_claimable(worker, session, upload_dir):
    doc = make_document(
        session, upload_dir, "policy.md", POLICY_MD.encode(), DocumentStatus.ready
    )
    result = tasks.ingest_document_task.apply(args=[str(doc.id), False])
    assert result.get() == "skipped: Document is ready"
    assert fresh(session, doc.id).status == DocumentStatus.ready


async def test_task_skips_an_unknown_document(worker):
    result = tasks.ingest_document_task.apply(args=[str(uuid.uuid4()), False])
    assert result.get().startswith("skipped")


async def test_permanent_failure_is_reported_without_retrying(
    worker, session, upload_dir, monkeypatch
):
    calls = []
    real = tasks.ingest_document

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(tasks, "ingest_document", counting)
    doc = make_document(session, upload_dir, "bad.pdf", b"%PDF-1.4\ngarbage that is not a pdf")

    result = tasks.ingest_document_task.apply(args=[str(doc.id), False])
    assert result.get() == "failed"
    assert calls == [1]
    assert fresh(session, doc.id).status == DocumentStatus.failed


async def test_transient_errors_are_retried_and_then_give_up(
    worker, session, upload_dir, monkeypatch
):
    calls = []

    def always_fails(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("embedding service down")

    monkeypatch.setattr(tasks, "ingest_document", always_fails)
    doc = make_document(session, upload_dir, "policy.md", POLICY_MD.encode())

    result = tasks.ingest_document_task.apply(args=[str(doc.id), False])
    assert result.failed()
    assert len(calls) == 4  # the first attempt plus three retries


async def test_task_succeeds_after_a_transient_error(worker, session, upload_dir, monkeypatch):
    calls = []
    real = tasks.ingest_document

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("temporary failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(tasks, "ingest_document", flaky)
    doc = make_document(session, upload_dir, "policy.md", POLICY_MD.encode())

    result = tasks.ingest_document_task.apply(args=[str(doc.id), False])
    assert result.get() == "ready"
    assert len(calls) == 2
    assert fresh(session, doc.id).status == DocumentStatus.ready


async def test_recover_stuck_documents(worker, session, upload_dir, monkeypatch):
    stale = make_document(
        session, upload_dir, "stale.txt", b"stale processing document body", DocumentStatus.processing
    )
    waiting = make_document(session, upload_dir, "waiting.txt", b"waiting uploaded document body")
    recent = make_document(session, upload_dir, "recent.txt", b"recent uploaded document body")
    failed = make_document(
        session, upload_dir, "failed.txt", b"failed document body", DocumentStatus.failed
    )
    ready = make_document(
        session, upload_dir, "ready.txt", b"ready document body", DocumentStatus.ready
    )
    for doc, age in ((stale, "2 hours"), (waiting, "10 minutes"), (failed, "10 minutes"), (ready, "10 minutes")):
        session.execute(
            text(f"UPDATE documents SET updated_at = now() - interval '{age}' WHERE id = :id"),
            {"id": doc.id},
        )
    session.commit()

    queued = []
    monkeypatch.setattr(
        tasks, "ingest_document_task", SimpleNamespace(delay=lambda doc_id: queued.append(doc_id))
    )

    result = tasks.recover_stuck_documents.apply().get()
    assert result == {"reset": 1, "requeued": 2}
    assert set(queued) == {str(stale.id), str(waiting.id)}  # not recent, failed or ready
    assert fresh(session, stale.id).status == DocumentStatus.uploaded