"""PostgreSQL full-text keyword retrieval for evaluation runs."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.evaluation.retrieval_eval import DEPTH, Retrieved, Retriever
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk


def postgres_keyword_retriever(
    session: Session,
    limit: int = DEPTH,
) -> Retriever:
    """Rank ready document chunks using PostgreSQL's English full-text search."""
    if limit < 1:
        raise ValueError("limit must be at least 1")

    def retrieve(question: str) -> list[Retrieved]:
        query = func.plainto_tsquery("english", question)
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