import sys
import time
import uuid

from app.ai.ingestion.pipeline import ingest_document
from app.ai.ingestion.vector_store import get_client
from app.db.sync_session import SyncSessionLocal

doc_id = uuid.UUID(sys.argv[1])
force = "--force" in sys.argv

start = time.perf_counter()
with SyncSessionLocal() as session:
    status = ingest_document(session, get_client(), doc_id, force=force)
print(f"{status.value} in {time.perf_counter() - start:.1f}s")