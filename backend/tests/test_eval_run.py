import hashlib
import json
import uuid

import pytest
import pytest_asyncio
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from app.ai.ingestion.pipeline import ingest_document
from app.core.config import ROOT_DIR, settings
from app.evaluation.run_retrieval import run_retrieval_eval
from app.models.document import Document, DocumentStatus
from app.models.eval_run import EvalRun, EvalStatus
from app.models.user import User
from app.evaluation.corpus import normalize
from app.evaluation.postgres_keyword import postgres_keyword_retriever
from app.models.document_chunk import DocumentChunk
from app.evaluation.bm25 import bm25_retriever
from app.evaluation.cross_encoder import cross_encoder_reranker
from app.evaluation.retrieval_eval import Retrieved
from app.evaluation.cross_encoder import DEFAULT_RERANKER_MODEL

DATASET = ROOT_DIR / "evaluation" / "datasets" / "kb-v1.jsonl"
CORPUS = ROOT_DIR / "evaluation" / "corpus"
MARKDOWN_FILES = ["refund-policy.md", "shipping-policy.md", "account-security.md"]


@pytest.fixture(autouse=True)
def upload_dir(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    return uploads


@pytest_asyncio.fixture
async def sync_engine(engine):
    eng = create_engine(settings.sync_database_url.set(database="supportai_test"), poolclass=NullPool)
    yield eng
    eng.dispose()


@pytest_asyncio.fixture
async def session(sync_engine):
    with Session(sync_engine, expire_on_commit=False) as s:
        yield s


@pytest.fixture
def qdrant():
    return QdrantClient(":memory:")


def ingest_markdown_corpus(session, qdrant, upload_dir) -> None:
    user = User(email=f"{uuid.uuid4()}@test.com", hashed_password="x")
    session.add(user)
    session.flush()
    for name in MARKDOWN_FILES:
        content = (CORPUS / name).read_bytes()
        doc_id = uuid.uuid4()
        stored = f"{doc_id}.md"
        (upload_dir / stored).write_bytes(content)
        session.add(
            Document(
                id=doc_id, uploaded_by=user.id, filename=name, file_type="md",
                size_bytes=len(content), content_hash=hashlib.sha256(content).hexdigest(),
                storage_path=stored,
            )
        )
        session.commit()
        assert ingest_document(session, qdrant, doc_id) == DocumentStatus.ready


async def test_run_is_scored_stored_and_reported(session, qdrant, upload_dir, tmp_path):
    ingest_markdown_corpus(session, qdrant, upload_dir)
    outcome = run_retrieval_eval(
        session, qdrant, DATASET, "test-run", reports_dir=tmp_path / "reports"
    )

    session.expire_all()
    run = session.get(EvalRun, outcome.run.id)
    assert run.status == EvalStatus.completed
    assert run.finished_at is not None
    assert run.name == "test-run"
    assert run.dataset_name == "kb-v1"
    assert len(run.dataset_version) == 12
    assert run.num_cases == 38
    assert run.config["retriever"] == "vector"
    assert run.config["embedding_model"] == settings.EMBEDDING_MODEL
    assert run.config["indexing"][0]["chunk_size"] == 1000

    m = run.metrics
    assert m["questions_scored"] == 23         # every answerable question about the markdown files
    assert m["questions_skipped"] == 5         # the five policy.pdf questions: that file is not ingested here
    assert m["evidences_unreachable"] == 5
    assert all(0.0 <= value <= 1.0 for value in m["overall"].values())
    assert m["overall"]["hit@10"] >= 0.95
    assert all(value is not None for value in m["top1_score_median"].values())

    report = json.loads(outcome.report_path.read_text(encoding="utf-8"))
    assert report["run_id"] == str(run.id)
    assert len(report["questions"]) == 23
    assert {u["file"] for u in report["unreachable"]} == {"policy.pdf"}


async def test_failed_run_is_recorded_and_raised(session, qdrant, tmp_path):
    reports = tmp_path / "reports"

    def broken(question):
        raise RuntimeError("search is down")

    with pytest.raises(RuntimeError, match="search is down"):
        run_retrieval_eval(session, qdrant, DATASET, "broken-run", retriever=broken, reports_dir=reports)

    session.expire_all()
    run = session.execute(select(EvalRun).where(EvalRun.name == "broken-run")).scalar_one()
    assert run.status == EvalStatus.failed
    assert "search is down" in run.error_message
    assert run.finished_at is not None
    assert not reports.exists()  # a failed run writes no report


async def test_run_with_nothing_to_score_fails(session, qdrant, tmp_path):
    with pytest.raises(RuntimeError, match="No question could be scored"):
        run_retrieval_eval(session, qdrant, DATASET, "empty-kb", retriever=lambda q: [], reports_dir=tmp_path)

    session.expire_all()
    run = session.execute(select(EvalRun).where(EvalRun.name == "empty-kb")).scalar_one()
    assert run.status == EvalStatus.failed
    assert "ingested" in run.error_message


async def test_postgres_keyword_retriever_returns_ranked_matching_chunks(
    session, qdrant, upload_dir
):
    ingest_markdown_corpus(session, qdrant, upload_dir)

    retrieve = postgres_keyword_retriever(session, limit=10)
    hits = retrieve("What is the refund window for annual plans?")

    assert hits
    assert len(hits) <= 10
    assert [hit.score for hit in hits] == sorted(
        (hit.score for hit in hits),
        reverse=True,
    )

    chunk_ids = [hit.chunk_id for hit in hits]
    contents = session.execute(
        select(DocumentChunk.content).where(DocumentChunk.id.in_(chunk_ids))
    ).scalars().all()
    normalized_contents = [normalize(content) for content in contents]

    assert any(
        "refunds are available within 30 days of purchase for annual plans"
        in content
        for content in normalized_contents
    )


async def test_runner_records_postgres_keyword_retriever(
    session, qdrant, upload_dir, tmp_path
):
    ingest_markdown_corpus(session, qdrant, upload_dir)

    outcome = run_retrieval_eval(
        session,
        None,
        DATASET,
        "test-postgres-keyword",
        reports_dir=tmp_path / "reports",
        retriever_name="postgres-keyword",
    )

    session.expire_all()
    run = session.get(EvalRun, outcome.run.id)

    assert run is not None
    assert run.status == EvalStatus.completed
    assert run.config["retriever"] == "postgres-keyword"
    assert run.config["embedding_model"] is None
    assert run.config["collection"] is None
    assert run.metrics["questions_scored"] == 23

    report = json.loads(outcome.report_path.read_text(encoding="utf-8"))
    assert report["config"]["retriever"] == "postgres-keyword"
    assert len(report["questions"]) == 23


async def test_runner_records_hybrid_rrf_retriever(
    session, qdrant, upload_dir, tmp_path
):
    ingest_markdown_corpus(session, qdrant, upload_dir)

    outcome = run_retrieval_eval(
        session,
        qdrant,
        DATASET,
        "test-hybrid-rrf",
        reports_dir=tmp_path / "reports",
        retriever_name="hybrid-rrf",
    )

    session.expire_all()
    run = session.get(EvalRun, outcome.run.id)

    assert run is not None
    assert run.status == EvalStatus.completed
    assert run.config["retriever"] == "hybrid-rrf"
    assert run.config["embedding_model"] == settings.EMBEDDING_MODEL
    assert run.config["collection"] == settings.QDRANT_COLLECTION
    assert run.config["fusion"] == {
    "method": "reciprocal_rank_fusion",
    "rank_constant": 60,
    "lexical_retriever": "postgres-keyword",
    }
    assert run.metrics["questions_scored"] == 23

    report = json.loads(outcome.report_path.read_text(encoding="utf-8"))
    assert report["config"]["retriever"] == "hybrid-rrf"
    assert len(report["questions"]) == 23

async def test_bm25_retriever_returns_ranked_matching_chunks(
    session, qdrant, upload_dir
):
    ingest_markdown_corpus(session, qdrant, upload_dir)

    retrieve = bm25_retriever(session, limit=10)
    hits = retrieve("What is the refund window for annual plans?")

    assert hits
    assert len(hits) <= 10
    assert [hit.score for hit in hits] == sorted(
        (hit.score for hit in hits),
        reverse=True,
    )

    chunk_ids = [hit.chunk_id for hit in hits]
    contents = session.execute(
        select(DocumentChunk.content).where(DocumentChunk.id.in_(chunk_ids))
    ).scalars().all()
    normalized_contents = [normalize(content) for content in contents]

    assert any(
        "refunds are available within 30 days of purchase for annual plans"
        in content
        for content in normalized_contents
    )

@pytest.mark.parametrize(
    "retriever_name",
    ["bm25", "hybrid-bm25-rrf"],
)
async def test_runner_records_bm25_retriever_variants(
    retriever_name, session, qdrant, upload_dir, tmp_path
):
    ingest_markdown_corpus(session, qdrant, upload_dir)

    qdrant_client = qdrant if retriever_name == "hybrid-bm25-rrf" else None

    outcome = run_retrieval_eval(
        session,
        qdrant_client,
        DATASET,
        f"test-{retriever_name}",
        reports_dir=tmp_path / "reports",
        retriever_name=retriever_name,
    )

    session.expire_all()
    run = session.get(EvalRun, outcome.run.id)

    assert run is not None
    assert run.status == EvalStatus.completed
    assert run.config["retriever"] == retriever_name
    assert run.metrics["questions_scored"] == 23

    if retriever_name == "bm25":
        assert run.config["embedding_model"] is None
        assert run.config["collection"] is None
        assert run.config["fusion"] is None
    else:
        assert run.config["embedding_model"] == settings.EMBEDDING_MODEL
        assert run.config["collection"] == settings.QDRANT_COLLECTION
        assert run.config["fusion"] == {
            "method": "reciprocal_rank_fusion",
            "rank_constant": 60,
            "lexical_retriever": "bm25",
        }

    report = json.loads(outcome.report_path.read_text(encoding="utf-8"))
    assert report["config"]["retriever"] == retriever_name
    assert len(report["questions"]) == 23

async def test_cross_encoder_reranker_reorders_candidates(
    session, qdrant, upload_dir
):
    ingest_markdown_corpus(session, qdrant, upload_dir)

    rows = session.execute(
        select(DocumentChunk.id, DocumentChunk.content)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == DocumentStatus.ready)
        .order_by(DocumentChunk.id)
        .limit(2)
    ).all()

    assert len(rows) == 2

    candidate_ids = [chunk_id for chunk_id, _ in rows]
    expected_pairs = [
        ("Which passage answers the question?", content)
        for _, content in rows
    ]

    class FakeCrossEncoder:
        def predict(self, pairs, *, batch_size, show_progress_bar):
            assert pairs == expected_pairs
            assert batch_size == 16
            assert show_progress_bar is False
            return [0.1, 0.9]

    candidates = lambda question: [
        Retrieved(chunk_id=chunk_id, score=1.0)
        for chunk_id in candidate_ids
    ]

    rerank = cross_encoder_reranker(
        session,
        candidates,
        model=FakeCrossEncoder(),
        reranker_weight=0.25,
    )
    hits = rerank("Which passage answers the question?")

    assert [hit.chunk_id for hit in hits] == [
        candidate_ids[1],
        candidate_ids[0],
    ]
    assert [hit.score for hit in hits] == pytest.approx(
        [1.0 + 0.25 / 61, 1.0 + 0.25 / 62]
    )

async def test_runner_records_reranked_hybrid_retriever(
    session, qdrant, upload_dir, tmp_path, monkeypatch
):
    ingest_markdown_corpus(session, qdrant, upload_dir)

    captured = {}

    def fake_reranker(session_arg, candidates, **kwargs):
        captured.update(kwargs)
        return candidates

    monkeypatch.setattr(
        "app.evaluation.run_retrieval.cross_encoder_reranker",
        fake_reranker,
    )

    outcome = run_retrieval_eval(
        session,
        qdrant,
        DATASET,
        "test-hybrid-bm25-reranked",
        reports_dir=tmp_path / "reports",
        retriever_name="hybrid-bm25-rrf-reranked",
    )

    session.expire_all()
    run = session.get(EvalRun, outcome.run.id)

    assert run is not None
    assert run.status == EvalStatus.completed
    assert run.config["retriever"] == "hybrid-bm25-rrf-reranked"
    assert run.config["fusion"]["lexical_retriever"] == "bm25"
    assert run.config["reranker"]["model"] == DEFAULT_RERANKER_MODEL
    assert run.config["reranker"]["candidate_limit"] > 0
    assert run.config["reranker"]["batch_size"] == 16
    assert captured == {
        "model_name": DEFAULT_RERANKER_MODEL,
        "limit": run.config["reranker"]["candidate_limit"],
        "batch_size": 16,
    }
    assert run.metrics["questions_scored"] == 23

    report = json.loads(outcome.report_path.read_text(encoding="utf-8"))
    assert report["config"]["retriever"] == "hybrid-bm25-rrf-reranked"
    assert len(report["questions"]) == 23