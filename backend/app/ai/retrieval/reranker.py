"""Cross-encoder reranking for runtime hybrid retrieval."""

import logging
import math
import os
from dataclasses import replace
from threading import Lock
from typing import Any, Sequence

from app.ai.retrieval.hybrid import RetrievedChunk


logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_RERANKER_CANDIDATE_LIMIT = 10
DEFAULT_RERANKER_OUTPUT_LIMIT = 10
DEFAULT_RERANKER_BATCH_SIZE = 16
DEFAULT_RERANKER_WEIGHT = 0.25
DEFAULT_RERANKER_RANK_CONSTANT = 60

_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = Lock()
_PREDICTION_LOCK = Lock()


def load_reranker_model(model_name: str = DEFAULT_RERANKER_MODEL) -> Any:
    """Lazily load and cache a CrossEncoder model by name."""
    if not model_name.strip():
        raise ValueError("model_name must not be empty.")

    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(model_name)
        if model is None:
            # Keep torch and sentence-transformers out of the default path.
            from sentence_transformers import CrossEncoder

            logger.info("Loading retrieval cross-encoder model=%s", model_name)
            model = CrossEncoder(model_name)
            _MODEL_CACHE[model_name] = model
        return model


def rerank_chunks(
    question: str,
    candidates: Sequence[RetrievedChunk],
    *,
    model_name: str = DEFAULT_RERANKER_MODEL,
    limit: int = DEFAULT_RERANKER_OUTPUT_LIMIT,
    batch_size: int = DEFAULT_RERANKER_BATCH_SIZE,
    model: Any | None = None,
    reranker_weight: float | None = None,
    rank_constant: int = DEFAULT_RERANKER_RANK_CONSTANT,
) -> list[RetrievedChunk]:
    """Blend cross-encoder ranks with the original hybrid retrieval scores."""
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
        raise ValueError(
            "reranker_weight must be finite and non-negative."
        )
    if rank_constant < 1:
        raise ValueError("rank_constant must be at least 1.")

    unique_candidates: list[RetrievedChunk] = []
    seen_ids: set[object] = set()
    for chunk in candidates:
        if chunk.id in seen_ids:
            continue
        seen_ids.add(chunk.id)
        unique_candidates.append(chunk)

    if not unique_candidates:
        return []

    if model is None:
        model = load_reranker_model(model_name)

    pairs = [(question, chunk.content) for chunk in unique_candidates]
    with _PREDICTION_LOCK:
        scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

    scored_candidates: list[tuple[RetrievedChunk, float, int]] = []
    for position, (chunk, score) in enumerate(
        zip(unique_candidates, scores, strict=True)
    ):
        cross_encoder_score = float(score)
        if not math.isfinite(cross_encoder_score):
            raise ValueError("Cross-encoder returned a non-finite score.")
        if not math.isfinite(chunk.score):
            raise ValueError("Hybrid retriever returned a non-finite score.")
        scored_candidates.append((chunk, cross_encoder_score, position))

    cross_encoder_order = sorted(
        scored_candidates,
        key=lambda item: (-item[1], item[2]),
    )
    reranker_rank_by_id = {
        chunk.id: rank
        for rank, (chunk, _, _) in enumerate(cross_encoder_order, start=1)
    }

    fused: list[tuple[float, int, RetrievedChunk]] = []
    for chunk, _, baseline_position in scored_candidates:
        reranker_rank = reranker_rank_by_id[chunk.id]
        fused_score = chunk.score + reranker_weight / (
            rank_constant + reranker_rank
        )
        fused.append((fused_score, baseline_position, chunk))

    fused.sort(key=lambda item: (-item[0], item[1]))
    return [
        replace(chunk, score=score)
        for score, _, chunk in fused[:limit]
    ]
