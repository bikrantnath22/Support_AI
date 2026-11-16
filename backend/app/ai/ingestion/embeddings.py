"""Text embeddings. CPU-bound and synchronous: call from a worker, not from a web request."""

import math
from functools import lru_cache

from fastembed import TextEmbedding

from app.ai.retrieval.redis_cache import (
    get_json,
    normalize_question,
    query_embedding_cache_key,
    set_json,
)
from app.core.config import settings


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    settings.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return TextEmbedding(
        model_name=settings.EMBEDDING_MODEL,
        cache_dir=str(settings.MODEL_CACHE_DIR),
    )


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed document chunks in batches. Output order matches input order."""
    if not texts:
        return []
    vectors = _model().embed(texts, batch_size=settings.EMBEDDING_BATCH_SIZE)
    return [vector.tolist() for vector in vectors]


def embed_query(text: str) -> list[float]:
    """Embed a query, reusing its cached vector when available."""
    normalized = normalize_question(text)
    if not normalized:
        return embed_passages([text])[0]

    key = query_embedding_cache_key(normalized, settings.EMBEDDING_MODEL)
    cached = get_json(key)

    if (
        isinstance(cached, list)
        and cached
        and all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in cached
        )
    ):
        return [float(value) for value in cached]

    vector = embed_passages([normalized])[0]
    set_json(
        key,
        vector,
        ttl_seconds=settings.QUERY_EMBEDDING_CACHE_TTL_SECONDS,
    )
    return vector


@lru_cache(maxsize=1)
def embedding_dimension() -> int:
    """Vector size of the configured model; the Qdrant collection must match it."""
    return len(embed_query("dimension probe"))