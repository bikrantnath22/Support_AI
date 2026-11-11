import hashlib
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
import pytest_asyncio
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from app.ai.ingestion import pipeline
from app.ai.ingestion.chunking import ChunkingConfig
from app.ai.ingestion.embeddings import embed_query
from app.ai.ingestion.parsers import ParsedSection
from app.ai.ingestion.pipeline import (
    DocumentNotFound,
    NotClaimable,
    ingest_document,
    reset_stale_processing,
)
from app.ai.ingestion.vector_store import chunk_point_id, search_vectors
from app.core.config import settings
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk
from app.models.user import User

POLICY_MD = """# Refund Policy

Refunds are available within 30 days of purchase for annual plans.
Monthly plans can be cancelled at any time, but the current month is not refunded.

## How refunds are processed

Approved refunds are returned to the original payment method within 5 to 7 business days.
Refunds for payments made by bank transfer can take up to 10 business days.

## Failed payments

If a payment fails, the customer is notified by email and the account stays active for 3 days.
To fix a failed payment, update the card under Billing > Payment methods.
"""

LONG_TEXT = " ".join(f"Sentence number {i} is about refunds and billing." for i in range(30))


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


def pg_chunks(session, doc_id) -> list[DocumentChunk]:
    session.expire_all()
    return list(
        session.execute(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc_id)
            .order_by(DocumentChunk.chunk_index)
        ).scalars()
    )


def qdrant_count(qdrant) -> int:
    name = settings.QDRANT_COLLECTION
    return qdrant.count(name, exact=True).count if qdrant.collection_exists(name) else 0


async def test_markdown_is_ingested_end_to_end(session, qdrant, upload_dir):
    doc = make_document(session, upload_dir, "policy.md", POLICY_MD.encode())
    assert ingest_document(session, qdrant, doc.id) == DocumentStatus.ready

    d = fresh(session, doc.id)
    rows = pg_chunks(session, doc.id)
    assert d.status == DocumentStatus.ready
    assert d.error_message is None
    assert d.chunk_count == len(rows) == qdrant_count(qdrant) == 3
    assert [r.id for r in rows] == [chunk_point_id(doc.id, i) for i in range(3)]
    assert [r.heading for r in rows] == [
        "Refund Policy",
        "How refunds are processed",
        "Failed payments",
    ]
    assert all(r.page_number is None for r in rows)
    assert d.ingest_config["embedding_model"] == settings.EMBEDDING_MODEL
    assert d.ingest_config["chunk_size"] == 1000
    assert d.ingest_config["skipped_pages"] == []

    # Postgres filled the keyword-search column by itself
    hits = session.execute(
        text(
            "SELECT count(*) FROM document_chunks "
            "WHERE search_vector @@ plainto_tsquery('english', 'bank transfer')"
        )
    ).scalar_one()
    assert hits == 1


async def test_ingested_chunks_are_found_by_meaning(session, qdrant, upload_dir):
    doc = make_document(session, upload_dir, "policy.md", POLICY_MD.encode())
    ingest_document(session, qdrant, doc.id)

    top = search_vectors(qdrant, embed_query("Can I pay by bank transfer?"), limit=1)[0]
    row = next(r for r in pg_chunks(session, doc.id) if r.chunk_index == top.chunk_index)
    assert row.heading == "How refunds are processed"


async def test_page_numbers_reach_postgres_and_qdrant(session, qdrant, upload_dir, monkeypatch):
    def fake_parse(path, file_type, skipped_pages=None):
        return iter(
            [
                ParsedSection("Refunds take seven business days to arrive.", page_number=3),
                ParsedSection("Monthly plans can be cancelled at any time.", page_number=7),
            ]
        )

    monkeypatch.setattr(pipeline, "parse_document", fake_parse)
    doc = make_document(session, upload_dir, "a.pdf", b"%PDF-1.4 placeholder")
    assert ingest_document(session, qdrant, doc.id) == DocumentStatus.ready

    assert [r.page_number for r in pg_chunks(session, doc.id)] == [3, 7]
    hits = search_vectors(qdrant, embed_query("how long do refunds take"), limit=2)
    assert {h.page_number for h in hits} == {3, 7}


async def test_skipped_pages_are_recorded(session, qdrant, upload_dir, monkeypatch):
    def fake_parse(path, file_type, skipped_pages=None):
        skipped_pages.extend([2, 5])
        yield ParsedSection("Some readable text on the first page of this file.", page_number=1)

    monkeypatch.setattr(pipeline, "parse_document", fake_parse)
    doc = make_document(session, upload_dir, "a.pdf", b"%PDF-1.4 placeholder")
    assert ingest_document(session, qdrant, doc.id) == DocumentStatus.ready
    assert fresh(session, doc.id).ingest_config["skipped_pages"] == [2, 5]


async def test_reingesting_twice_creates_no_duplicates(session, qdrant, upload_dir):
    doc = make_document(session, upload_dir, "policy.md", POLICY_MD.encode())
    ingest_document(session, qdrant, doc.id)
    assert ingest_document(session, qdrant, doc.id, force=True) == DocumentStatus.ready
    assert len(pg_chunks(session, doc.id)) == qdrant_count(qdrant) == 3
    assert fresh(session, doc.id).chunk_count == 3


async def test_reingesting_with_fewer_chunks_leaves_no_stale_data(session, qdrant, upload_dir):
    doc = make_document(session, upload_dir, "long.txt", LONG_TEXT.encode())
    ingest_document(session, qdrant, doc.id, ChunkingConfig(chunk_size=200, chunk_overlap=0))
    first = len(pg_chunks(session, doc.id))
    assert first >= 5

    ingest_document(
        session, qdrant, doc.id, ChunkingConfig(chunk_size=1000, chunk_overlap=0), force=True
    )
    second = len(pg_chunks(session, doc.id))
    assert second < first
    assert qdrant_count(qdrant) == second == fresh(session, doc.id).chunk_count


async def test_ready_and_processing_documents_cannot_be_claimed(session, qdrant, upload_dir):
    for status in (DocumentStatus.ready, DocumentStatus.processing):
        doc = make_document(
            session, upload_dir, f"{status.value}.txt", f"content of the {status.value} file".encode(), status
        )
        with pytest.raises(NotClaimable):
            ingest_document(session, qdrant, doc.id)
        assert fresh(session, doc.id).status == status

    # force may re-index a ready document, but never one that is being processed
    with pytest.raises(NotClaimable):
        ingest_document(session, qdrant, doc.id, force=True)
    assert qdrant_count(qdrant) == 0


async def test_unknown_document(session, qdrant):
    with pytest.raises(DocumentNotFound):
        ingest_document(session, qdrant, uuid.uuid4())


async def test_corrupt_pdf_fails_cleanly(session, qdrant, upload_dir):
    doc = make_document(session, upload_dir, "bad.pdf", b"%PDF-1.4\ngarbage that is not a pdf")
    assert ingest_document(session, qdrant, doc.id) == DocumentStatus.failed

    d = fresh(session, doc.id)
    assert d.status == DocumentStatus.failed
    assert "PDF" in d.error_message
    assert d.chunk_count == 0
    assert pg_chunks(session, doc.id) == []
    assert qdrant_count(qdrant) == 0


async def test_missing_file_fails_cleanly(session, qdrant, upload_dir):
    doc = make_document(session, upload_dir, "gone.txt", b"this file will be deleted")
    (upload_dir / doc.storage_path).unlink()
    assert ingest_document(session, qdrant, doc.id) == DocumentStatus.failed
    assert "missing" in fresh(session, doc.id).error_message


@pytest.mark.parametrize(
    "name, content",
    [("blank.txt", b"   \n\n  "), ("tiny.txt", b"hi there")],
)
async def test_files_without_usable_text_fail(session, qdrant, upload_dir, name, content):
    doc = make_document(session, upload_dir, name, content)
    assert ingest_document(session, qdrant, doc.id) == DocumentStatus.failed

    d = fresh(session, doc.id)
    assert "text" in d.error_message
    assert d.chunk_count == 0
    assert pg_chunks(session, doc.id) == []
    assert qdrant_count(qdrant) == 0


async def test_failure_midway_leaves_nothing_and_can_be_retried(
    session, qdrant, upload_dir, monkeypatch
):
    doc = make_document(session, upload_dir, "long.txt", LONG_TEXT.encode())
    config = ChunkingConfig(chunk_size=200, chunk_overlap=0)
    monkeypatch.setattr(settings, "EMBEDDING_BATCH_SIZE", 2)

    real_embed = pipeline.embed_passages
    calls = {"n": 0}

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 2:  # the first batch is already stored when this one fails
            raise RuntimeError("embedding service down")
        return real_embed(texts)

    monkeypatch.setattr(pipeline, "embed_passages", flaky)

    with pytest.raises(RuntimeError):
        ingest_document(session, qdrant, doc.id, config)
    d = fresh(session, doc.id)
    assert d.status == DocumentStatus.failed
    assert d.error_message == "Ingestion failed: RuntimeError"
    assert d.chunk_count == 0
    assert pg_chunks(session, doc.id) == []
    assert qdrant_count(qdrant) == 0  # the first batch was cleaned up too

    # a failed document can be claimed again, and the retry succeeds
    assert ingest_document(session, qdrant, doc.id, config) == DocumentStatus.ready
    d = fresh(session, doc.id)
    stored = len(pg_chunks(session, doc.id))
    assert d.error_message is None
    assert d.chunk_count == stored == qdrant_count(qdrant)
    assert stored > 2


async def test_concurrent_ingestion_runs_once(sync_engine, session, qdrant, upload_dir):
    doc = make_document(session, upload_dir, "policy.md", POLICY_MD.encode())
    doc_id = doc.id

    def run(_):
        with Session(sync_engine, expire_on_commit=False) as s:
            try:
                return ingest_document(s, qdrant, doc_id)
            except NotClaimable:
                return "not claimable"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, range(2)))

    assert sorted(str(r.value if hasattr(r, "value") else r) for r in results) == [
        "not claimable",
        "ready",
    ]
    assert len(pg_chunks(session, doc_id)) == qdrant_count(qdrant) == 3


async def test_stale_processing_documents_are_reset(session, upload_dir):
    old = make_document(
        session, upload_dir, "old.txt", b"old document body text", DocumentStatus.processing
    )
    recent = make_document(
        session, upload_dir, "recent.txt", b"recent document body text", DocumentStatus.processing
    )
    session.execute(
        text("UPDATE documents SET updated_at = now() - interval '2 hours' WHERE id = :id"),
        {"id": old.id},
    )
    session.commit()

    assert reset_stale_processing(session, timedelta(minutes=30)) == [old.id]
    assert fresh(session, old.id).status == DocumentStatus.uploaded
    assert fresh(session, recent.id).status == DocumentStatus.processing