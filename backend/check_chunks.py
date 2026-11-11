import statistics
import sys
from pathlib import Path

from app.ai.ingestion.chunking import ChunkingConfig, chunk_sections
from app.ai.ingestion.parsers import parse_document

path = Path(sys.argv[1])
size = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 150

sections = parse_document(path, path.suffix.lstrip(".").lower())
chunks = list(chunk_sections(sections, ChunkingConfig(size, overlap)))
lengths = [len(c.text) for c in chunks]
print(
    f"size={size} overlap={overlap}: {len(chunks)} chunks | "
    f"chars min {min(lengths)} / median {statistics.median(lengths):.0f} / max {max(lengths)}"
)
mid = chunks[len(chunks) // 2]
print(f"\nsample chunk {mid.index} (page {mid.page_number}):\n{mid.text}")