"""Runtime vector + BM25 hybrid retrieval with citation metadata."""

import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from qdrant_client import QdrantClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ai.ingestion.embeddings import embed_query
from app.ai.ingestion.vector_store import search_vectors
from app.ai.retrieval.redis_cache import (
    get_json,
    normalize_question,
    retrieval_result_cache_key,
    set_json,
)
from app.core.config import settings
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk


_TOKEN = re.compile(r"[a-z0-9]+")
_SESSION_FINGERPRINT_KEY = "supportai_ready_corpus_fingerprint"


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with fields needed to build a cited answer."""

    id: uuid.UUID
    document_id: uuid.UUID
    score: float
    filename: str
    page_number: int | None
    heading: str | None
    content: str


class BM25Index:
    """In-memory BM25 index built from chunks in ready documents."""

    def __init__(
        self,
        corpus: list[tuple[uuid.UUID, list[str]]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than 0.")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")

        self._corpus = corpus
        self._k1 = k1
        self._b = b
        self._document_count = len(corpus)
        self._lengths = [len(tokens) for _, tokens in corpus]
        self._average_length = (
            sum(self._lengths) / self._document_count
            if self._document_count
            else 0.0
        )
        self._term_frequencies = [Counter(tokens) for _, tokens in corpus]

        self._document_frequencies: Counter[str] = Counter()
        for _, tokens in corpus:
            self._document_frequencies.update(set(tokens))

    @classmethod
    def from_session(cls, session: Session) -> "BM25Index":
        """Load ready document chunks and build the BM25 index."""
        rows = session.execute(
            select(DocumentChunk.id, DocumentChunk.content)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == DocumentStatus.ready)
        ).all()

        corpus = [
            (chunk_id, _tokenize(content))
            for chunk_id, content in rows
        ]
        return cls(corpus)

    def search(
        self,
        question: str,
        *,
        limit: int = 10,
    ) -> list[tuple[uuid.UUID, float]]:
        """Return BM25-ranked chunk IDs and scores."""
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        if not self._document_count:
            return []

        query_terms = list(dict.fromkeys(_tokenize(question)))
        if not query_terms:
            return []

        results: list[tuple[uuid.UUID, float]] = []

        for index, (chunk_id, _) in enumerate(self._corpus):
            length = self._lengths[index]
            frequencies = self._term_frequencies[index]
            score = 0.0

            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue

                document_frequency = self._document_frequencies[term]
                inverse_document_frequency = math.log1p(
                    (self._document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                length_normalization = self._k1 * (
                    1 - self._b
                    + self._b * length / max(self._average_length, 1.0)
                )
                score += inverse_document_frequency * (
                    frequency * (self._k1 + 1)
                    / (frequency + length_normalization)
                )

            if score > 0:
                results.append((chunk_id, score))

        results.sort(key=lambda item: (-item[1], str(item[0])))
        return results[:limit]


def _knowledge_base_version(session: Session) -> str:
    """Return the version fingerprint for ready knowledge-base chunks."""
    fingerprint = session.info.get(_SESSION_FINGERPRINT_KEY)

    if (
        isinstance(fingerprint, tuple)
        and len(fingerprint) == 2
        and isinstance(fingerprint[0], int)
        and (fingerprint[1] is None or isinstance(fingerprint[1], datetime))
    ):
        count, latest_update = fingerprint
    else:
        count, latest_update = session.execute(
            select(
                func.count(DocumentChunk.id),
                func.max(Document.updated_at),
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == DocumentStatus.ready)
        ).one()
        count = int(count or 0)

    update_token = latest_update.isoformat() if latest_update else "none"
    return f"chunks={count};latest_update={update_token}"


def _serialize_chunks(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "id": str(chunk.id),
            "document_id": str(chunk.document_id),
            "score": chunk.score,
            "filename": chunk.filename,
            "page_number": chunk.page_number,
            "heading": chunk.heading,
            "content": chunk.content,
        }
        for chunk in chunks
    ]


def _deserialize_chunks(value: Any) -> list[RetrievedChunk] | None:
    if not isinstance(value, list):
        return None

    chunks: list[RetrievedChunk] = []
    try:
        for item in value:
            if not isinstance(item, dict):
                return None

            page_number = item.get("page_number")
            if page_number is not None and not isinstance(page_number, int):
                return None

            heading = item.get("heading")
            if heading is not None and not isinstance(heading, str):
                return None

            score = float(item["score"])
            if not math.isfinite(score):
                return None

            chunks.append(
                RetrievedChunk(
                    id=uuid.UUID(str(item["id"])),
                    document_id=uuid.UUID(str(item["document_id"])),
                    score=score,
                    filename=str(item["filename"]),
                    page_number=page_number,
                    heading=heading,
                    content=str(item["content"]),
                )
            )
    except (KeyError, TypeError, ValueError):
        return None

    return chunks


def retrieve_hybrid(
    session: Session,
    qdrant: QdrantClient,
    bm25_index: BM25Index,
    question: str,
    *,
    limit: int = 10,
    candidate_limit: int = 10,
    rank_constant: int = 60,
    collection: str | None = None,
) -> list[RetrievedChunk]:
    """Retrieve ready chunks with vector + BM25 RRF and citation metadata."""
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    if candidate_limit < 1:
        raise ValueError("candidate_limit must be at least 1.")
    if rank_constant < 1:
        raise ValueError("rank_constant must be at least 1.")

    normalized_question = normalize_question(question)
    if not normalized_question:
        return []

    collection_name = collection or settings.QDRANT_COLLECTION
    kb_version = _knowledge_base_version(session)

    cache_key = retrieval_result_cache_key(
        normalized_question,
        knowledge_base_version=kb_version,
        collection=collection_name,
        embedding_model=settings.EMBEDDING_MODEL,
        limit=limit,
        candidate_limit=candidate_limit,
        rank_constant=rank_constant,
    )

    cached = _deserialize_chunks(get_json(cache_key))
    if cached is not None:
        return cached

    vector_hits = search_vectors(
        qdrant,
        embed_query(normalized_question),
        limit=candidate_limit,
        collection=collection_name,
    )
    bm25_hits = bm25_index.search(
        normalized_question,
        limit=candidate_limit,
    )

    candidate_ids = {
        hit.id for hit in vector_hits
    } | {
        chunk_id for chunk_id, _ in bm25_hits
    }

    if not candidate_ids:
        set_json(
            cache_key,
            [],
            ttl_seconds=settings.RETRIEVAL_CACHE_TTL_SECONDS,
        )
        return []

    ready_ids = set(
        session.scalars(
            select(DocumentChunk.id)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                DocumentChunk.id.in_(candidate_ids),
                Document.status == DocumentStatus.ready,
            )
        ).all()
    )

    fused_scores: dict[uuid.UUID, float] = {}

    for ranking in (
        [hit.id for hit in vector_hits],
        [chunk_id for chunk_id, _ in bm25_hits],
    ):
        seen: set[uuid.UUID] = set()
        rank = 0

        for chunk_id in ranking:
            if chunk_id not in ready_ids or chunk_id in seen:
                continue

            seen.add(chunk_id)
            rank += 1
            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0)
                + 1.0 / (rank_constant + rank)
            )

    ordered_ids = sorted(
        fused_scores,
        key=lambda chunk_id: (-fused_scores[chunk_id], str(chunk_id)),
    )[:limit]

    if not ordered_ids:
        set_json(
            cache_key,
            [],
            ttl_seconds=settings.RETRIEVAL_CACHE_TTL_SECONDS,
        )
        return []

    rows = session.execute(
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.filename,
            DocumentChunk.page_number,
            DocumentChunk.heading,
            DocumentChunk.content,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            DocumentChunk.id.in_(ordered_ids),
            Document.status == DocumentStatus.ready,
        )
    ).all()

    chunks_by_id = {
        row.id: RetrievedChunk(
            id=row.id,
            document_id=row.document_id,
            score=fused_scores[row.id],
            filename=row.filename,
            page_number=row.page_number,
            heading=row.heading,
            content=row.content,
        )
        for row in rows
    }

    results = [
        chunks_by_id[chunk_id]
        for chunk_id in ordered_ids
        if chunk_id in chunks_by_id
    ]

    set_json(
        cache_key,
        _serialize_chunks(results),
        ttl_seconds=settings.RETRIEVAL_CACHE_TTL_SECONDS,
    )
    return results