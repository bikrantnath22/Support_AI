import sys
import time
from pathlib import Path

import numpy as np

from app.ai.ingestion.chunking import ChunkingConfig, chunk_sections
from app.ai.ingestion.embeddings import embed_passages, embed_query
from app.ai.ingestion.parsers import parse_document

path = Path(sys.argv[1])
queries = sys.argv[2:]

chunks = list(
    chunk_sections(parse_document(path, path.suffix.lstrip(".").lower()), ChunkingConfig())
)
embed_query("warm up")  # loads the model first, so the timing below is clean

start = time.perf_counter()
vectors = np.array(embed_passages([c.text for c in chunks]))
elapsed = time.perf_counter() - start
print(
    f"embedded {len(chunks)} chunks in {elapsed:.1f}s "
    f"({len(chunks) / elapsed:.1f} chunks/s), shape {vectors.shape}"
)

norms = np.linalg.norm(vectors, axis=1)
for q in queries:
    qv = np.array(embed_query(q))
    scores = vectors @ qv / (norms * np.linalg.norm(qv))
    print(f"\nQ: {q}")
    for i in np.argsort(-scores)[:3]:
        c = chunks[i]
        where = f"page {c.page_number}" if c.page_number else c.heading
        print(f"  {scores[i]:.3f}  [{where}]  {c.text[:90]!r}")