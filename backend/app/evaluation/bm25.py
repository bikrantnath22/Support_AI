"""BM25 keyword retrieval for evaluation runs."""

import math
import re
from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.evaluation.retrieval_eval import DEPTH, Retrieved, Retriever
from app.models.document import Document, DocumentStatus
from app.models.document_chunk import DocumentChunk


_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def bm25_retriever(
    session: Session,
    limit: int = DEPTH,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> Retriever:
    """Build a BM25 retriever over chunks of ready documents."""
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    if k1 <= 0:
        raise ValueError("k1 must be greater than 0.")
    if not 0 <= b <= 1:
        raise ValueError("b must be between 0 and 1.")

    rows = session.execute(
        select(DocumentChunk.id, DocumentChunk.content)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == DocumentStatus.ready)
    ).all()

    corpus = [
        (chunk_id, _tokenize(content))
        for chunk_id, content in rows
    ]
    document_count = len(corpus)

    if document_count == 0:
        return lambda question: []

    document_lengths = [len(tokens) for _, tokens in corpus]
    average_length = sum(document_lengths) / document_count

    term_frequencies = [
        Counter(tokens)
        for _, tokens in corpus
    ]

    document_frequencies: Counter[str] = Counter()
    for _, tokens in corpus:
        document_frequencies.update(set(tokens))

    def retrieve(question: str) -> list[Retrieved]:
        query_terms = list(dict.fromkeys(_tokenize(question)))
        if not query_terms:
            return []

        scored: list[tuple[object, float]] = []

        for index, (chunk_id, _) in enumerate(corpus):
            length = document_lengths[index]
            frequencies = term_frequencies[index]
            score = 0.0

            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue

                doc_frequency = document_frequencies[term]
                inverse_document_frequency = math.log1p(
                    (document_count - doc_frequency + 0.5)
                    / (doc_frequency + 0.5)
                )

                length_normalization = k1 * (
                    1 - b + b * length / average_length
                )
                score += inverse_document_frequency * (
                    frequency * (k1 + 1)
                    / (frequency + length_normalization)
                )

            if score > 0:
                scored.append((chunk_id, score))

        scored.sort(key=lambda item: (-item[1], str(item[0])))

        return [
            Retrieved(chunk_id=chunk_id, score=score)
            for chunk_id, score in scored[:limit]
        ]

    return retrieve