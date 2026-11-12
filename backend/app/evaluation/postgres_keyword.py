"""PostgreSQL full-text keyword retrieval for evaluation runs."""

import re

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.evaluation.retrieval_eval import DEPTH, Retrieved, Retriever
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk


_QUERY_TOKEN = re.compile(r"[A-Za-z0-9]+")


def postgres_keyword_retriever(
    session: Session,
    limit: int = DEPTH,
) -> Retriever:
    """Rank ready document chunks using PostgreSQL English full-text search."""
    if limit < 1:
        raise ValueError("limit must be at least 1")

    def retrieve(question: str) -> list[Retrieved]:
        terms = _QUERY_TOKEN.findall(question)
        if not terms:
            return []

        # OR lets a relevant chunk match some query terms even when the
        # document does not use every word in the customer's question.
        query = func.websearch_to_tsquery(
            "english",
            " or ".join(terms),
        )
        rank = func.ts_rank_cd(DocumentChunk.search_vector, query)

        statement = (
            select(DocumentChunk.id, rank.label("score"))
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                Document.status == DocumentStatus.ready,
                DocumentChunk.search_vector.op("@@")(query),
            )
            .order_by(rank.desc(), DocumentChunk.id.asc())
            .limit(limit)
        )

        rows = session.execute(statement).all()
        return [
            Retrieved(chunk_id=chunk_id, score=float(score))
            for chunk_id, score in rows
        ]

    return retrieve