import uuid

import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from app.ai.ingestion.embeddings import embed_passages, embed_query, embedding_dimension
from app.ai.ingestion.vector_store import (
    ChunkPoint,
    CollectionMismatch,
    chunk_point_id,
    delete_document_points,
    ensure_collection,
    search_vectors,
    upsert_points,
)
from app.core.config import settings

DIM = 384
NAME = settings.QDRANT_COLLECTION

PASSAGES = [
    "Refunds are processed within 7 business days after approval.",
    "Passwords can be reset from the login page using the Forgot password link.",
    "The office is closed on public holidays and weekends.",
    "Premium plans include priority email support and a dedicated account manager.",
]


def vec(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i] = 1.0
    return v


def point(doc, i, page=None, heading=None, vector=None) -> ChunkPoint:
    return ChunkPoint(
        id=chunk_point_id(doc, i),
        vector=vector if vector is not None else vec(i),
        document_id=doc,
        chunk_index=i,
        page_number=page,
        heading=heading,
    )


def count(client) -> int:
    return client.count(NAME, exact=True).count


class FakeClient:
    """Stands in for Qdrant to test batching and retries without a server."""

    def __init__(self, failures=()):
        self.failures = list(failures)
        self.calls: list[int] = []

    def upsert(self, collection_name, points, wait):
        self.calls.append(len(points))
        if self.failures:
            raise self.failures.pop(0)


@pytest.fixture
def qdrant():
    client = QdrantClient(":memory:")
    ensure_collection(client)
    return client


@pytest.fixture(scope="module")
def passage_vectors():
    return embed_passages(PASSAGES)


def test_chunk_point_id_is_deterministic():
    doc = uuid.uuid4()
    assert chunk_point_id(doc, 0) == chunk_point_id(doc, 0)
    assert chunk_point_id(doc, 0) != chunk_point_id(doc, 1)
    assert chunk_point_id(doc, 0) != chunk_point_id(uuid.uuid4(), 0)


def test_ensure_collection_creates_it_and_can_be_repeated():
    client = QdrantClient(":memory:")
    ensure_collection(client)
    ensure_collection(client)  # safe to repeat
    params = client.get_collection(NAME).config.params.vectors
    assert params.size == embedding_dimension() == DIM
    assert params.distance == models.Distance.COSINE


def test_ensure_collection_rejects_a_collection_built_for_another_model():
    client = QdrantClient(":memory:")
    client.create_collection(
        NAME, vectors_config=models.VectorParams(size=8, distance=models.Distance.COSINE)
    )
    with pytest.raises(CollectionMismatch):
        ensure_collection(client)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("How do I get my money back?", 0),
        ("I forgot my credentials and cannot log in", 1),
        ("What days is the office not open?", 2),
    ],
)
def test_search_finds_the_right_passage_by_meaning(qdrant, passage_vectors, question, expected):
    doc = uuid.uuid4()
    upsert_points(qdrant, [point(doc, i, vector=v) for i, v in enumerate(passage_vectors)])
    hits = search_vectors(qdrant, embed_query(question), limit=4)
    assert hits[0].chunk_index == expected, [(h.chunk_index, round(h.score, 3)) for h in hits]


def test_search_hits_carry_the_citation_metadata(qdrant):
    doc = uuid.uuid4()
    upsert_points(
        qdrant, [point(doc, 0, page=3, heading=None), point(doc, 1, page=None, heading="Refunds")]
    )
    first = search_vectors(qdrant, vec(0), limit=1)[0]
    second = search_vectors(qdrant, vec(1), limit=1)[0]
    assert (first.id, first.document_id, first.chunk_index) == (chunk_point_id(doc, 0), doc, 0)
    assert (first.page_number, first.heading) == (3, None)
    assert (second.chunk_index, second.page_number, second.heading) == (1, None, "Refunds")
    assert first.score == pytest.approx(1.0, abs=1e-3)


def test_search_on_an_empty_collection_returns_nothing(qdrant):
    assert search_vectors(qdrant, vec(0)) == []


def test_upserting_the_same_chunks_twice_creates_no_duplicates(qdrant):
    doc = uuid.uuid4()
    points = [point(doc, i) for i in range(3)]
    upsert_points(qdrant, points)
    upsert_points(qdrant, points)
    assert count(qdrant) == 3


def test_search_can_be_limited_to_one_document(qdrant):
    a, b = uuid.uuid4(), uuid.uuid4()
    upsert_points(qdrant, [point(a, i) for i in range(3)])
    upsert_points(qdrant, [point(b, i, vector=vec(3 + i)) for i in range(3)])

    everything = search_vectors(qdrant, vec(0), limit=10)
    only_b = search_vectors(qdrant, vec(0), limit=10, document_id=b)
    assert {h.document_id for h in everything} == {a, b}
    assert len(only_b) == 3
    assert {h.document_id for h in only_b} == {b}


def test_deleting_a_document_leaves_the_others_alone(qdrant):
    a, b = uuid.uuid4(), uuid.uuid4()
    upsert_points(qdrant, [point(a, i) for i in range(3)])
    upsert_points(qdrant, [point(b, i, vector=vec(3 + i)) for i in range(3)])

    delete_document_points(qdrant, a)
    remaining = search_vectors(qdrant, vec(3), limit=10)
    assert count(qdrant) == 3
    assert {h.document_id for h in remaining} == {b}


def test_reingesting_with_fewer_chunks_leaves_no_stale_points(qdrant):
    doc = uuid.uuid4()
    upsert_points(qdrant, [point(doc, i) for i in range(3)])
    assert count(qdrant) == 3

    delete_document_points(qdrant, doc)  # what the pipeline does before re-ingesting
    upsert_points(qdrant, [point(doc, i) for i in range(2)])
    hits = search_vectors(qdrant, vec(0), limit=10)
    assert count(qdrant) == 2
    assert {h.chunk_index for h in hits} == {0, 1}


def test_upsert_sends_points_in_batches():
    doc = uuid.uuid4()
    fake = FakeClient()
    points = [point(doc, i, vector=[0.0] * DIM) for i in range(10)]
    assert upsert_points(fake, points, batch_size=3) == 10
    assert fake.calls == [3, 3, 3, 1]


def test_transient_errors_are_retried():
    doc = uuid.uuid4()
    timeout = ResponseHandlingException(TimeoutError("timed out"))
    fake = FakeClient(failures=[timeout, timeout])
    count_sent = upsert_points(
        fake, [point(doc, 0, vector=[0.0] * DIM)], retries=3, retry_delay=0
    )
    assert count_sent == 1
    assert fake.calls == [1, 1, 1]  # two failures, then success


def test_permanent_errors_are_not_retried():
    doc = uuid.uuid4()
    fake = FakeClient(failures=[ValueError("bad payload")])
    with pytest.raises(ValueError):
        upsert_points(fake, [point(doc, 0, vector=[0.0] * DIM)], retries=3, retry_delay=0)
    assert fake.calls == [1]


def test_retries_give_up_after_the_limit():
    doc = uuid.uuid4()
    timeout = ResponseHandlingException(TimeoutError("timed out"))
    fake = FakeClient(failures=[timeout, timeout, timeout])
    with pytest.raises(ResponseHandlingException):
        upsert_points(fake, [point(doc, 0, vector=[0.0] * DIM)], retries=3, retry_delay=0)
    assert fake.calls == [1, 1, 1]