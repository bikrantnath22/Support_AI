from types import SimpleNamespace
import uuid

import pytest

from app.ai.retrieval import hybrid, redis_cache
from app.core.config import settings


def test_retrieve_hybrid_caches_results_and_reuses_them(monkeypatch):
    chunk_id = uuid.uuid4()
    document_id = uuid.uuid4()
    cache = {}
    writes = []

    monkeypatch.setattr(
        hybrid, "_knowledge_base_version", lambda session: "kb-v1"
    )
    monkeypatch.setattr(
        hybrid, "get_json", lambda key: cache.get(key)
    )
    monkeypatch.setattr(
        hybrid, "embed_query", lambda question: [0.5]
    )
    monkeypatch.setattr(
        hybrid,
        "search_vectors",
        lambda *args, **kwargs: [SimpleNamespace(id=chunk_id)],
    )

    def cache_write(key, value, *, ttl_seconds):
        writes.append(ttl_seconds)
        cache[key] = value

    monkeypatch.setattr(hybrid, "set_json", cache_write)

    class FakeBm25:
        def search(self, question, *, limit):
            return []

    row = SimpleNamespace(
        id=chunk_id,
        document_id=document_id,
        filename="policy.pdf",
        page_number=15,
        heading="Availability",
        content="A current copy is available in each department.",
    )

    class FakeSession:
        def scalars(self, statement):
            return SimpleNamespace(all=lambda: [chunk_id])

        def execute(self, statement):
            return SimpleNamespace(all=lambda: [row])

    first = hybrid.retrieve_hybrid(
        FakeSession(), object(), FakeBm25(), "Where is the current copy?"
    )

    assert len(first) == 1
    assert first[0].content == row.content
    assert writes == [settings.RETRIEVAL_CACHE_TTL_SECONDS]

    monkeypatch.setattr(
        hybrid,
        "search_vectors",
        lambda *args, **kwargs: pytest.fail(
            "A retrieval-cache hit should skip vector search"
        ),
    )

    second = hybrid.retrieve_hybrid(
        None, None, None, "Where is the current copy?"
    )

    assert second == first


def test_retrieval_cache_key_changes_when_knowledge_base_changes():
    shared = {
        "collection": "supportai_kb",
        "embedding_model": "test-model",
        "limit": 5,
        "candidate_limit": 10,
        "rank_constant": 60,
    }

    old_key = redis_cache.retrieval_result_cache_key(
        "Where is the current copy?",
        knowledge_base_version="kb-v1",
        **shared,
    )
    new_key = redis_cache.retrieval_result_cache_key(
        "Where is the current copy?",
        knowledge_base_version="kb-v2",
        **shared,
    )

    assert old_key != new_key


def test_redis_cache_errors_do_not_raise(monkeypatch):
    class BrokenRedis:
        def get(self, key):
            raise ConnectionError("Redis unavailable")

        def set(self, key, value, *, ex):
            raise ConnectionError("Redis unavailable")

    monkeypatch.setattr(redis_cache, "_client", lambda: BrokenRedis())

    assert redis_cache.get_json("test-key") is None
    redis_cache.set_json("test-key", {"value": 1}, ttl_seconds=60)