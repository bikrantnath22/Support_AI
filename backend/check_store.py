import sys
import time
import uuid
from pathlib import Path

from app.ai.ingestion.chunking import ChunkingConfig, chunk_sections
from app.ai.ingestion.embeddings import embed_passages, embed_query
from app.ai.ingestion.parsers import parse_document
from app.ai.ingestion.vector_store import (
    ChunkPoint,
    chunk_point_id,
    delete_document_points,
    ensure_collection,
    get_client,
    search_vectors,
    upsert_points,
)
from app.core.config import settings

path = Path(sys.argv[1])
queries = sys.argv[2:]

client = get_client()
ensure_collection(client)
doc_id = uuid.uuid4()  # throwaway document: everything below is deleted at the end

chunks = list(
    chunk_sections(parse_document(path, path.suffix.lstrip(".").lower()), ChunkingConfig())
)
vectors = embed_passages([c.text for c in chunks])
points = [
    ChunkPoint(chunk_point_id(doc_id, c.index), v, doc_id, c.index, c.page_number, c.heading)
    for c, v in zip(chunks, vectors)
]

try:
    start = time.perf_counter()
    stored = upsert_points(client, points)
    print(f"upserted {stored} points in {time.perf_counter() - start:.1f}s")
    for q in queries:
        print(f"\nQ: {q}")
        for h in search_vectors(client, embed_query(q), limit=3, document_id=doc_id):
            c = chunks[h.chunk_index]
            where = f"page {h.page_number}" if h.page_number else h.heading
            print(f"  {h.score:.3f}  [{where}]  {c.text[:90]!r}")
finally:
    delete_document_points(client, doc_id)
    left = client.count(settings.QDRANT_COLLECTION, exact=True).count
    print(f"\ncleaned up; points left in collection: {left}")