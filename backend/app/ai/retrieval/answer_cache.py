"""Short-lived semantic cache for critic-approved knowledge-base answers."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from threading import Lock
from typing import Any

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.ai.ingestion.embeddings import embed_query, embedding_dimension
from app.ai.ingestion.vector_store import get_client
from app.ai.retrieval.hybrid import RetrievedChunk
from app.ai.retrieval.redis_cache import get_json, normalize_question, set_json
from app.core.config import settings
from app.memory.language_preferences import extract_response_language


logger = logging.getLogger(__name__)

_CACHE_NAMESPACE = "supportai:cache:v1:answer"
_CACHE_FORMAT_VERSION = "grounded-answer-v3"
_POINT_NAMESPACE = uuid.UUID("a45b71a5-b433-4ef7-8fd6-e3fa8e607c41")
_REFERENCE = re.compile(r"\[S(\d+)\]")
_EMAIL = re.compile(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b")
_UUID = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_LONG_IDENTIFIER = re.compile(
    r"\b(?:\d{8,}|[A-Z]{2,}[-_]?[A-Z0-9]*\d[A-Z0-9-]{5,})\b",
    re.IGNORECASE,
)
_PHONE_NUMBER = re.compile(
    r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})"
    r"[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PAYMENT_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_STYLE_PREFERENCE = re.compile(
    r"^(?:"
    r"(?:please\s+)?(?:keep|make)\s+(?:your\s+)?"
    r"(?:answers?|responses?|replies?)\s+"
    r"(?:concise|brief|short|simple|detailed|direct)"
    r"|(?:please\s+)?remember(?:\s+that)?\s+i\s+"
    r"(?:prefer|want|like)\s+"
    r"(?:(?:my\s+)?(?:answers?|responses?|replies?)\s+to\s+be\s+)?"
    r"(?:concise|brief|short|simple|detailed|direct)"
    r"(?:\s+(?:answers?|responses?|replies?))?"
    r")\s*[.!]?\s*$",
    re.IGNORECASE,
)

_collection_lock = Lock()
_cleanup_lock = Lock()
_ready_collections: set[str] = set()
_last_cleanup: dict[str, float] = {}


@dataclass(frozen=True)
class CachedAnswer:
    """A previously approved answer with citations rebound to current chunks."""

    content: str
    citations: list[dict[str, object]]
    model_name: str


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _point_id(cache_key: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, cache_key))


def _safe_preferences(customer_context: list[str] | None) -> list[str] | None:
    """Return only language and reply-style preferences; reject other memories."""
    safe: list[str] = []
    for item in customer_context or []:
        if not isinstance(item, str):
            return None
        if not item.strip():
            continue

        text = " ".join(item.split())
        language = extract_response_language(text)
        if language:
            safe.append(f"language:{language.casefold()}")
        elif _STYLE_PREFERENCE.fullmatch(text):
            safe.append(f"style:{text.casefold().rstrip('.!? ')}")
        else:
            return None

    return sorted(set(safe))


def _has_personal_identifier(text: str) -> bool:
    return bool(
        _EMAIL.search(text)
        or _UUID.search(text)
        or _LONG_IDENTIFIER.search(text)
        or _PHONE_NUMBER.search(text)
        or _SSN.search(text)
        or _PAYMENT_CARD.search(text)
    )


def _request_identity(
    question: str,
    *,
    knowledge_base_version: str,
    response_language: str | None,
    customer_context: list[str] | None,
    model_name: str,
) -> tuple[str, str, str] | None:
    if not knowledge_base_version or not knowledge_base_version.strip():
        return None
    if not model_name or not model_name.strip():
        return None

    normalized_question = normalize_question(question)
    if not normalized_question or _has_personal_identifier(normalized_question):
        return None

    preferences = _safe_preferences(customer_context)
    if preferences is None:
        return None

    language = (response_language or "English").strip().casefold()
    preference_hash = _digest(preferences)
    return normalized_question, language, preference_hash


def _is_exact_completed_repeat(
    question: str,
    conversation_history: list[dict[str, str]] | None,
) -> bool:
    """Allow cache reuse only when the latest completed turn asked this question."""
    if not conversation_history:
        return True
    if len(conversation_history) < 2:
        return False

    latest_message = conversation_history[-1]
    if (
        not isinstance(latest_message, dict)
        or latest_message.get("role") != "assistant"
    ):
        return False

    previous_question = next(
        (
            message.get("content")
            for message in reversed(conversation_history[:-1])
            if isinstance(message, dict) and message.get("role") == "user"
        ),
        None,
    )
    if not isinstance(previous_question, str) or not previous_question.strip():
        return False

    return normalize_question(previous_question).casefold() == normalize_question(
        question
    ).casefold()


def _cache_key(
    normalized_question: str,
    *,
    knowledge_base_version: str,
    language: str,
    preference_hash: str,
    evidence_ids: list[str],
    model_name: str,
) -> str:
    digest = _digest(
        {
            "question": normalized_question.casefold(),
            "knowledge_base_version": knowledge_base_version,
            "language": language,
            "preference_hash": preference_hash,
            "evidence_ids": sorted(evidence_ids),
            "model_name": model_name,
            "answer_version": _CACHE_FORMAT_VERSION,
        }
    )
    return f"{_CACHE_NAMESPACE}:{digest}"


def _ensure_collection(client: QdrantClient) -> str:
    collection = settings.SEMANTIC_ANSWER_CACHE_COLLECTION
    with _collection_lock:
        if collection in _ready_collections:
            return collection

        dimension = embedding_dimension()
        if not client.collection_exists(collection):
            try:
                client.create_collection(
                    collection_name=collection,
                    vectors_config=models.VectorParams(
                        size=dimension,
                        distance=models.Distance.COSINE,
                    ),
                )
            except UnexpectedResponse:
                if not client.collection_exists(collection):
                    raise

        vectors = client.get_collection(collection).config.params.vectors
        if not isinstance(vectors, models.VectorParams) or vectors.size != dimension:
            raise ValueError(
                f"Semantic answer cache collection '{collection}' has an "
                f"unexpected vector dimension; expected {dimension}."
            )

        for name, schema in (
            ("knowledge_base_version", models.PayloadSchemaType.KEYWORD),
            ("response_language", models.PayloadSchemaType.KEYWORD),
            ("preference_hash", models.PayloadSchemaType.KEYWORD),
            ("model_name", models.PayloadSchemaType.KEYWORD),
            ("answer_version", models.PayloadSchemaType.KEYWORD),
            ("expires_at", models.PayloadSchemaType.INTEGER),
        ):
            client.create_payload_index(collection, name, schema)

        _ready_collections.add(collection)
        return collection


def _cleanup_expired(client: QdrantClient, collection: str, now: int) -> None:
    interval = settings.SEMANTIC_ANSWER_CACHE_CLEANUP_INTERVAL_SECONDS
    if interval < 1:
        return

    with _cleanup_lock:
        last_cleanup = _last_cleanup.get(collection, 0.0)
        current_time = time.monotonic()
        if current_time - last_cleanup < interval:
            return
        _last_cleanup[collection] = current_time

    client.delete(
        collection_name=collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="expires_at",
                        range=models.Range(lt=now),
                    )
                ]
            )
        ),
        wait=True,
    )


def _lookup_filter(
    *,
    knowledge_base_version: str,
    language: str,
    preference_hash: str,
    model_name: str,
    now: int,
) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="knowledge_base_version",
                match=models.MatchValue(value=knowledge_base_version),
            ),
            models.FieldCondition(
                key="response_language",
                match=models.MatchValue(value=language),
            ),
            models.FieldCondition(
                key="preference_hash",
                match=models.MatchValue(value=preference_hash),
            ),
            models.FieldCondition(
                key="model_name",
                match=models.MatchValue(value=model_name),
            ),
            models.FieldCondition(
                key="answer_version",
                match=models.MatchValue(value=_CACHE_FORMAT_VERSION),
            ),
            models.FieldCondition(
                key="expires_at",
                range=models.Range(gte=now),
            ),
        ]
    )


def _rebind_citations(
    record: dict[str, Any],
    chunks: list[RetrievedChunk],
) -> CachedAnswer | None:
    content = record.get("content")
    citations = record.get("citations")
    if not isinstance(content, str) or not content.strip():
        return None
    if not isinstance(citations, list) or not citations:
        return None

    current_chunks = {
        str(chunk.id): (index, chunk)
        for index, chunk in enumerate(chunks[:6], start=1)
    }
    reference_map: dict[int, int] = {}
    rebound: list[dict[str, object]] = []

    for citation in citations:
        if not isinstance(citation, dict):
            return None
        old_reference = citation.get("reference")
        chunk_id = citation.get("chunk_id")
        if not isinstance(old_reference, str) or not isinstance(chunk_id, str):
            return None
        match = re.fullmatch(r"S(\d+)", old_reference)
        current = current_chunks.get(chunk_id)
        if match is None or current is None:
            return None

        old_number = int(match.group(1))
        new_number, chunk = current
        reference_map[old_number] = new_number
        rebound.append(
            {
                "reference": f"S{new_number}",
                "chunk_id": str(chunk.id),
                "document_id": str(chunk.document_id),
                "source": chunk.filename,
                "page": chunk.page_number,
                "heading": chunk.heading,
            }
        )

    answer_references = {
        int(number) for number in _REFERENCE.findall(content)
    }
    if not answer_references or not answer_references.issubset(reference_map):
        return None

    rebound_content = _REFERENCE.sub(
        lambda match: f"[S{reference_map[int(match.group(1))]}]",
        content,
    )
    model_name = record.get("model_name")
    if not isinstance(model_name, str) or not model_name:
        return None

    return CachedAnswer(
        content=rebound_content,
        citations=rebound,
        model_name=model_name,
    )


def get_cached_answer(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    knowledge_base_version: str | None,
    response_language: str | None,
    customer_context: list[str] | None,
    conversation_history: list[dict[str, str]] | None,
    original_question: str | None = None,
    model_name: str,
) -> CachedAnswer | None:
    """Find a close, current, evidence-compatible cached answer."""
    if not settings.SEMANTIC_ANSWER_CACHE_ENABLED:
        return None
    history_question = original_question or question
    if (
        not knowledge_base_version
        or not chunks
        or not _is_exact_completed_repeat(history_question, conversation_history)
    ):
        return None

    identity = _request_identity(
        question,
        knowledge_base_version=knowledge_base_version,
        response_language=response_language,
        customer_context=customer_context,
        model_name=model_name,
    )
    if identity is None:
        return None
    normalized_question, language, preference_hash = identity

    threshold = settings.SEMANTIC_ANSWER_CACHE_SIMILARITY_THRESHOLD
    candidate_limit = settings.SEMANTIC_ANSWER_CACHE_CANDIDATES
    if not 0 < threshold <= 1 or candidate_limit < 1:
        logger.error("Semantic answer cache has invalid lookup settings.")
        return None

    try:
        client = get_client()
        collection = _ensure_collection(client)
        now = int(time.time())
        _cleanup_expired(client, collection, now)
        result = client.query_points(
            collection_name=collection,
            query=embed_query(normalized_question),
            query_filter=_lookup_filter(
                knowledge_base_version=knowledge_base_version,
                language=language,
                preference_hash=preference_hash,
                model_name=model_name,
                now=now,
            ),
            limit=candidate_limit,
            with_payload=True,
        )
    except Exception as exc:
        logger.warning(
            "Semantic answer cache lookup failed: %s",
            type(exc).__name__,
        )
        return None

    for point in result.points:
        if point.score is None or point.score < threshold:
            continue
        payload = point.payload or {}
        cache_key = payload.get("cache_key")
        if not isinstance(cache_key, str):
            continue
        record = get_json(cache_key)
        if not isinstance(record, dict):
            continue
        cached = _rebind_citations(record, chunks)
        if cached is None:
            continue

        logger.info(
            "SEMANTIC_ANSWER_CACHE_HIT similarity=%.4f",
            point.score,
        )
        return cached

    logger.info("SEMANTIC_ANSWER_CACHE_MISS")
    return None


def store_approved_answer(
    question: str,
    answer: Any,
    chunks: list[RetrievedChunk],
    *,
    knowledge_base_version: str | None,
    response_language: str | None,
    customer_context: list[str] | None,
    conversation_history: list[dict[str, str]] | None,
    original_question: str | None = None,
    critic_supported: bool,
    needs_handoff: bool,
) -> None:
    """Store only cited answers that the Critic accepted for the current evidence."""
    if not settings.SEMANTIC_ANSWER_CACHE_ENABLED:
        return
    history_question = original_question or question
    if not critic_supported or needs_handoff or not knowledge_base_version:
        return
    if not chunks or not _is_exact_completed_repeat(
        history_question,
        conversation_history,
    ):
        return

    content = getattr(answer, "content", None)
    citations = getattr(answer, "citations", None)
    model_name = getattr(answer, "model_name", None)
    if (
        not isinstance(content, str)
        or not content.strip()
        or not isinstance(citations, list)
        or not citations
        or not isinstance(model_name, str)
        or not model_name
        or _has_personal_identifier(content)
    ):
        return

    identity = _request_identity(
        question,
        knowledge_base_version=knowledge_base_version,
        response_language=response_language,
        customer_context=customer_context,
        model_name=model_name,
    )
    if identity is None:
        return
    normalized_question, language, preference_hash = identity

    chunk_ids = {str(chunk.id) for chunk in chunks[:6]}
    evidence_ids: list[str] = []
    for citation in citations:
        if not isinstance(citation, dict):
            return
        chunk_id = citation.get("chunk_id")
        reference = citation.get("reference")
        if (
            not isinstance(chunk_id, str)
            or chunk_id not in chunk_ids
            or not isinstance(reference, str)
            or not re.fullmatch(r"S\d+", reference)
        ):
            return
        evidence_ids.append(chunk_id)

    if not evidence_ids or not _REFERENCE.search(content):
        return

    cache_key = _cache_key(
        normalized_question,
        knowledge_base_version=knowledge_base_version,
        language=language,
        preference_hash=preference_hash,
        evidence_ids=evidence_ids,
        model_name=model_name,
    )
    ttl = settings.SEMANTIC_ANSWER_CACHE_TTL_SECONDS
    if ttl < 1:
        return

    record = {
        "content": content,
        "citations": citations,
        "model_name": model_name,
    }

    try:
        client = get_client()
        collection = _ensure_collection(client)
        now = int(time.time())
        expires_at = now + ttl

        set_json(cache_key, record, ttl_seconds=ttl)
        client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=_point_id(cache_key),
                    vector=embed_query(normalized_question),
                    payload={
                        "cache_key": cache_key,
                        "knowledge_base_version": knowledge_base_version,
                        "response_language": language,
                        "preference_hash": preference_hash,
                        "model_name": model_name,
                        "answer_version": _CACHE_FORMAT_VERSION,
                        "expires_at": expires_at,
                    },
                )
            ],
            wait=True,
        )
        _cleanup_expired(client, collection, now)
        logger.info("SEMANTIC_ANSWER_CACHE_STORED")
    except Exception as exc:
        logger.warning(
            "Semantic answer cache write failed: %s",
            type(exc).__name__,
        )
