"""Text embeddings. CPU-bound and synchronous: call from a worker, not from a web request."""

from functools import lru_cache

from fastembed import TextEmbedding

from app.core.config import settings


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    settings.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return TextEmbedding(
        model_name=settings.EMBEDDING_MODEL,
        cache_dir=str(settings.MODEL_CACHE_DIR),
    )


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed document chunks, in batches. Output order matches input order."""
    if not texts:
        return []
    vectors = _model().embed(texts, batch_size=settings.EMBEDDING_BATCH_SIZE)
    return [v.tolist() for v in vectors]


def embed_query(text: str) -> list[float]:
    """Embed a user question. Kept separate from passages because some models need a
    different prefix for queries; this is the one place that would change."""
    return embed_passages([text])[0]


@lru_cache(maxsize=1)
def embedding_dimension() -> int:
    """Vector size of the configured model (the Qdrant collection must match it)."""
    return len(embed_query("dimension probe"))