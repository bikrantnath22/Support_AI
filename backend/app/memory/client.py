"""Mem0 client configuration for SupportAI customer memory."""

from functools import lru_cache

from mem0 import Memory

from app.ai.ingestion.vector_store import get_client as get_qdrant_client
from app.core.config import BACKEND_DIR, settings


MEMORY_COLLECTION = "supportai_customer_memory_v1"
MEMORY_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MEMORY_EMBEDDING_DIMS = 384
MEMORY_HISTORY_DB = BACKEND_DIR / "storage" / "mem0" / "history.db"

GROQ_MODEL = "openai/gpt-oss-20b"


@lru_cache(maxsize=1)
def get_memory() -> Memory:
    """Return the configured Mem0 client."""
    key_setting = settings.GROQ_API_KEY
    groq_api_key = (
        key_setting.get_secret_value().strip()
        if key_setting is not None
        else ""
    )
    if not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is missing or blank.")

    MEMORY_HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)

    config = {
        "llm": {
            "provider": "groq",
            "config": {
                "model": GROQ_MODEL,
                "api_key": groq_api_key,
                "temperature": 0.1,
                "max_tokens": 128,
            },
        },
        "embedder": {
            "provider": "fastembed",
            "config": {
                "model": MEMORY_EMBEDDING_MODEL,
                "embedding_dims": MEMORY_EMBEDDING_DIMS,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "client": get_qdrant_client(),
                "collection_name": MEMORY_COLLECTION,
                "embedding_model_dims": MEMORY_EMBEDDING_DIMS,
            },
        },
        "history_db_path": str(MEMORY_HISTORY_DB),
    }

    return Memory.from_config(config)