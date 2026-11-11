import sys
import time
from pathlib import Path

from app.ai.ingestion.parsers import parse_document

path = Path(sys.argv[1])
start = time.perf_counter()
sections = chars = 0
for s in parse_document(path, path.suffix.lstrip(".").lower()):
    sections += 1
    chars += len(s.text)
    if sections == 1:
        print("first section:", s.page_number, s.heading, repr(s.text[:120]))
print(f"{sections} sections, {chars} chars, {time.perf_counter() - start:.1f}s")