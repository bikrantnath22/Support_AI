"""Qdrant access for knowledge-base chunks.

Synchronous on purpose: ingestion runs in a Celery worker. Every function takes the
client as an argument, so tests can pass an in-memory client instead of the cloud one.
"""

import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import batched
from typing import TypeVar

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.ai.ingestion.embeddings import embedding_dimension
from app.core.config import settings

# Fixed forever: it is part of the id scheme. Changing it would change every chunk id.
_ID_NAMESPACE = uuid.UUID("8f4c1d2e-6b3a-4f5e-9c7d-2a1b0e9f8d7c")

T = TypeVar("T")


class CollectionMismatch(Exception):
    """The collection exists but was built for a different embedding model."""


@dataclass(frozen=True)
class ChunkPoint:
    id: uuid.UUID
    vector: list[float]
    document_id: uuid.UUID
    chunk_index: int
    page_number: int | None
    heading: str | None


@dataclass(frozen=True)
class SearchHit:
    id: uuid.UUID
    score: float
    document_id: uuid.UUID
    chunk_index: int
    page_number: int | None
    heading: str | None


def chunk_point_id(document_id: uuid.UUID, chunk_index: int) -> uuid.UUID:
    """Same document and position always give the same id, so re-ingesting overwrites."""
    return uuid.uuid5(_ID_NAMESPACE, f"{document_id}:{chunk_index}")


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY, timeout=30)


def _name(collection: str | None) -> str:
    return collection or settings.QDRANT_COLLECTION


def _document_filter(document_id: uuid.UUID) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="document_id", match=models.MatchValue(value=str(document_id))
            )
        ]
    )


def ensure_collection(client: QdrantClient, collection: str | None = None) -> None:
    """Create the collection if missing, then check it fits the current embedding model."""
    name = _name(collection)
    dimension = embedding_dimension()

    if not client.collection_exists(name):
        try:
            client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=dimension, distance=models.Distance.COSINE
                ),
            )
        except UnexpectedResponse:
            if not client.collection_exists(name):  # another worker created it first: fine
                raise

    vectors = client.get_collection(name).config.params.vectors
    if not isinstance(vectors, models.VectorParams) or vectors.size != dimension:
        raise CollectionMismatch(
            f"Collection '{name}' does not match embedding model '{settings.EMBEDDING_MODEL}' "
            f"({dimension} dimensions). Use another collection name or recreate it."
        )

    # Safe to repeat. These keep filtering and deleting by document fast on big collections.
    client.create_payload_index(name, "document_id", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, "page_number", models.PayloadSchemaType.INTEGER)


def _is_transient(error: Exception) -> bool:
    if isinstance(error, ResponseHandlingException):  # network errors and timeouts
        return True
    if isinstance(error, UnexpectedResponse):
        status = error.status_code or 0
        return status == 429 or status >= 500
    return False


def _retry(call: Callable[[], T], retries: int, delay: float) -> T:
    for attempt in range(1, retries + 1):
        try:
            return call()
        except Exception as error:
            if attempt == retries or not _is_transient(error):
                raise
            time.sleep(delay * attempt)
    raise AssertionError("unreachable")


def upsert_points(
    client: QdrantClient,
    points: Iterable[ChunkPoint],
    collection: str | None = None,
    batch_size: int | None = None,
    retries: int = 3,
    retry_delay: float = 1.0,
) -> int:
    """Store points in batches. Same ids overwrite, so this is safe to run again."""
    name = _name(collection)
    size = batch_size or settings.QDRANT_UPSERT_BATCH
    total = 0
    for batch in batched(points, size):
        structs = [
            models.PointStruct(
                id=str(p.id),
                vector=p.vector,
                payload={
                    "document_id": str(p.document_id),
                    "chunk_index": p.chunk_index,
                    "page_number": p.page_number,
                    "heading": p.heading,
                },
            )
            for p in batch
        ]
        _retry(
            lambda s=structs: client.upsert(collection_name=name, points=s, wait=True),
            retries,
            retry_delay,
        )
        total += len(batch)
    return total


def delete_document_points(
    client: QdrantClient, document_id: uuid.UUID, collection: str | None = None
) -> None:
    client.delete(
        collection_name=_name(collection),
        points_selector=models.FilterSelector(filter=_document_filter(document_id)),
        wait=True,
    )


def search_vectors(
    client: QdrantClient,
    vector: list[float],
    limit: int = 10,
    document_id: uuid.UUID | None = None,
    collection: str | None = None,
) -> list[SearchHit]:
    result = client.query_points(
        collection_name=_name(collection),
        query=vector,
        query_filter=_document_filter(document_id) if document_id else None,
        limit=limit,
        with_payload=True,
    )
    hits: list[SearchHit] = []
    for p in result.points:
        payload = p.payload or {}
        hits.append(
            SearchHit(
                id=uuid.UUID(str(p.id)),
                score=p.score,
                document_id=uuid.UUID(payload["document_id"]),
                chunk_index=payload["chunk_index"],
                page_number=payload.get("page_number"),
                heading=payload.get("heading"),
            )
        )
    return hits