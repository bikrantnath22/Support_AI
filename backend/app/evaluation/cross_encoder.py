"""Cross-encoder reranking for retrieval evaluation."""

import math
import os
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.evaluation.retrieval_eval import DEPTH, Retrieved, Retriever
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_RERANKER_WEIGHT = 0.25
DEFAULT_RERANKER_RANK_CONSTANT = 60


def cross_encoder_reranker(
    session: Session,
    candidates: Retriever,
    *,
    model_name: str = DEFAULT_RERANKER_MODEL,
    limit: int = DEPTH,
    batch_size: int = 16,
    model: Any | None = None,
    reranker_weight: float | None = None,
    rank_constant: int = DEFAULT_RERANKER_RANK_CONSTANT,
) -> Retriever:
    """Rerank retrieved ready-document chunks with a CrossEncoder.

    The CrossEncoder is loaded once when this function is called. It scores
    each (question, chunk) pair, then blends cross-encoder rank with the
    original hybrid retrieval score.
    """
    if not model_name.strip():
        raise ValueError("model_name must not be empty.")
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if reranker_weight is None:
        configured_weight = os.getenv("RETRIEVAL_RERANKER_WEIGHT")
        try:
            reranker_weight = (
                DEFAULT_RERANKER_WEIGHT
                if configured_weight is None
                else float(configured_weight)
            )
        except ValueError as exc:
            raise ValueError(
                "RETRIEVAL_RERANKER_WEIGHT must be a valid number."
            ) from exc
    if not math.isfinite(reranker_weight) or reranker_weight < 0:
        raise ValueError("reranker_weight must be finite and non-negative.")
    if rank_constant < 1:
        raise ValueError("rank_constant must be at least 1.")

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

        scored = [
            (hit, float(score), position)
            for position, (hit, score) in enumerate(
                zip(rankable, scores, strict=True)
            )
        ]
        if any(not math.isfinite(score) for _, score, _ in scored):
            raise ValueError("Cross-encoder returned a non-finite score.")
        if any(not math.isfinite(hit.score) for hit, _, _ in scored):
            raise ValueError("Hybrid retriever returned a non-finite score.")

        cross_encoder_order = sorted(
            scored,
            key=lambda item: (-item[1], item[2], str(item[0].chunk_id)),
        )
        reranker_rank_by_id = {
            hit.chunk_id: rank
            for rank, (hit, _, _) in enumerate(cross_encoder_order, start=1)
        }

        fused = []
        for hit, _, baseline_position in scored:
            reranker_rank = reranker_rank_by_id[hit.chunk_id]
            fused_score = hit.score + reranker_weight / (
                rank_constant + reranker_rank
            )
            fused.append((fused_score, baseline_position, hit.chunk_id))

        fused.sort(key=lambda item: (-item[0], item[1], str(item[2])))
        return [
            Retrieved(chunk_id=chunk_id, score=score)
            for score, _, chunk_id in fused[:limit]
        ]
    return retrieve