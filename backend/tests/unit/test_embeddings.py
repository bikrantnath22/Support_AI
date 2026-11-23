import math

import pytest
from app.ai.ingestion import embeddings
from app.ai.ingestion.embeddings import embed_passages, embed_query, embedding_dimension

PASSAGES = [
    "Refunds are processed within 7 business days after approval.",
    "Passwords can be reset from the login page using the Forgot password link.",
    "The office is closed on public holidays and weekends.",
    "Premium plans include priority email support and a dedicated account manager.",
]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


@pytest.fixture(scope="module")
def passage_vectors():
    return embed_passages(PASSAGES)


def test_dimension_matches_the_vectors():
    assert embedding_dimension() == 384
    assert len(embed_query("hello")) == embedding_dimension()


def test_empty_input_returns_empty_list():
    assert embed_passages([]) == []


def test_batch_keeps_order_and_matches_single_embeddings(passage_vectors):
    assert len(passage_vectors) == len(PASSAGES)
    for text, from_batch in zip(PASSAGES, passage_vectors):
        alone = embed_passages([text])[0]
        assert cosine(from_batch, alone) > 0.999


def test_embedding_is_deterministic():
    first = embed_query("How do I reset my password?")
    second = embed_query("How do I reset my password?")
    assert cosine(first, second) > 0.9999


@pytest.mark.parametrize(
    "question, expected",
    [
        ("How do I get my money back?", 0),               # shares no keywords with the answer
        ("I forgot my credentials and cannot log in", 1),
        ("What days is the office not open?", 2),
    ],
)
def test_questions_find_the_right_passage_by_meaning(passage_vectors, question, expected):
    q = embed_query(question)
    scores = [cosine(q, p) for p in passage_vectors]
    best = max(range(len(scores)), key=scores.__getitem__)
    assert best == expected, f"scores: {[round(s, 3) for s in scores]}"


def test_very_long_text_does_not_crash():
    vectors = embed_passages(["word " * 20000])
    assert len(vectors) == 1
    assert len(vectors[0]) == 384

def test_embed_query_uses_cached_vector_without_reembedding(monkeypatch):
    cached_vector = [0.1, 0.2]
    writes = []

    monkeypatch.setattr(embeddings, "get_json", lambda key: cached_vector)
    monkeypatch.setattr(
        embeddings,
        "embed_passages",
        lambda texts: pytest.fail("A cache hit should not embed the query"),
    )
    monkeypatch.setattr(
        embeddings,
        "set_json",
        lambda *args, **kwargs: writes.append((args, kwargs)),
    )

    assert embeddings.embed_query("  Reset my password?  ") == cached_vector
    assert writes == []


def test_embed_query_computes_and_caches_on_miss(monkeypatch):
    embedded_texts = []
    writes = []
    expected_vector = [0.3, 0.4]

    monkeypatch.setattr(embeddings, "get_json", lambda key: None)

    def fake_embed_passages(texts):
        embedded_texts.append(texts)
        return [expected_vector]

    monkeypatch.setattr(embeddings, "embed_passages", fake_embed_passages)
    monkeypatch.setattr(
        embeddings,
        "set_json",
        lambda *args, **kwargs: writes.append((args, kwargs)),
    )

    question = "  How do I reset my password?  "
    assert embeddings.embed_query(question) == expected_vector
    assert embedded_texts == [["How do I reset my password?"]]
    assert len(writes) == 1
    assert writes[0][0][1] == expected_vector
    assert writes[0][1]["ttl_seconds"] == (
        embeddings.settings.QUERY_EMBEDDING_CACHE_TTL_SECONDS
    )