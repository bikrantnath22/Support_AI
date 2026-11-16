"""Redis helpers for query-embedding and retrieval-result caches."""

import hashlib
import json
import logging
import unicodedata
from functools import lru_cache
from typing import Any

from redis import Redis

from app.core.config import settings


logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _client() -> Redis:
    """Create one Redis cache client per process."""
    return Redis.from_url(
        settings.REDIS_CACHE_URL,
        decode_responses=True,
        socket_connect_timeout=0.25,
        socket_timeout=0.25,
        health_check_interval=30,
    )


def normalize_question(question: str) -> str:
    """Normalize whitespace and Unicode while preserving the wording."""
    normalized = unicodedata.normalize("NFKC", question)
    return " ".join(normalized.split())


def _cache_key(namespace: str, value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    return f"supportai:cache:v1:{namespace}:{digest}"


def query_embedding_cache_key(question: str, model_name: str) -> str:
    """Build a key for a query embedding."""
    return _cache_key(
        "query-embedding",
        {
            "question": normalize_question(question),
            "embedding_model": model_name,
        },
    )


def retrieval_result_cache_key(
    question: str,
    *,
    knowledge_base_version: str,
    collection: str,
    embedding_model: str,
    limit: int,
    candidate_limit: int,
    rank_constant: int,
) -> str:
    """Build a key for hybrid retrieval results."""
    return _cache_key(
        "retrieval-results",
        {
            "question": normalize_question(question),
            "knowledge_base_version": knowledge_base_version,
            "retriever_version": "hybrid-vector-bm25-rrf-v1",
            "collection": collection,
            "embedding_model": embedding_model,
            "limit": limit,
            "candidate_limit": candidate_limit,
            "rank_constant": rank_constant,
        },
    )


def get_json(key: str) -> Any | None:
    """Read a JSON value. Cache failures fall through to normal retrieval."""
    try:
        value = _client().get(key)
        if value is None:
            return None
        return json.loads(value)
    except Exception as exc:
        logger.warning("Redis cache read failed: %s", type(exc).__name__)
        return None


def set_json(key: str, value: Any, *, ttl_seconds: int) -> None:
    """Write a JSON value. Cache failures do not break retrieval."""
    if ttl_seconds < 1:
        return

    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        _client().set(key, encoded, ex=ttl_seconds)
    except Exception as exc:
        logger.warning("Redis cache write failed: %s", type(exc).__name__)