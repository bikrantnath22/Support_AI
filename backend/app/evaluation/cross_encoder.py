"""Cross-encoder reranking for retrieval evaluation."""

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.evaluation.retrieval_eval import DEPTH, Retrieved, Retriever
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def cross_encoder_reranker(
    session: Session,
    candidates: Retriever,
    *,
    model_name: str = DEFAULT_RERANKER_MODEL,
    limit: int = DEPTH,
    batch_size: int = 16,
    model: Any | None = None,
) -> Retriever:
    """Rerank retrieved ready-document chunks with a CrossEncoder.

    The CrossEncoder is loaded once when this function is called. It scores
    each (question, chunk) pair, then returns the highest-scoring chunks.
    """
    if not model_name.strip():
        raise ValueError("model_name must not be empty.")
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if model is None:
        # Import lazily so vector, PostgreSQL, and BM25 runs don't load PyTorch.
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(model_name)

    def retrieve(question: str) -> list[Retrieved]:
        unique_candidates: list[Retrieved] = []
        seen_ids: set[object] = set()

        for hit in candidates(question):
            if hit.chunk_id in seen_ids:
                continue
            seen_ids.add(hit.chunk_id)
            unique_candidates.append(hit)

        if not unique_candidates:
            return []

        candidate_ids = [hit.chunk_id for hit in unique_candidates]
        rows = session.execute(
            select(DocumentChunk.id, DocumentChunk.content)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                DocumentChunk.id.in_(candidate_ids),
                Document.status == DocumentStatus.ready,
            )
        ).all()
        content_by_id = {
            chunk_id: content
            for chunk_id, content in rows
        }

        rankable = [
            hit
            for hit in unique_candidates
            if hit.chunk_id in content_by_id
        ]
        if not rankable:
            return []

        pairs = [
            (question, content_by_id[hit.chunk_id])
            for hit in rankable
        ]
        scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

        ranked = [
            (float(score), position, hit.chunk_id)
            for position, (hit, score) in enumerate(
                zip(rankable, scores, strict=True)
            )
        ]
        ranked.sort(
            key=lambda item: (-item[0], item[1], str(item[2]))
        )

        return [
            Retrieved(chunk_id=chunk_id, score=score)
            for score, _, chunk_id in ranked[:limit]
        ]

    return retrieve