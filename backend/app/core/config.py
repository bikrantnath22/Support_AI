from decimal import Decimal
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

BACKEND_DIR = Path(__file__).resolve().parents[2]   # E:\SupportAI\backend
ROOT_DIR = Path(__file__).resolve().parents[3]      # E:\SupportAI


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    APP_NAME: str = "SupportAI"
    ENVIRONMENT: str = "development"

    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_DB: str
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432

    QDRANT_URL: str
    QDRANT_API_KEY: str

    JWT_SECRET: str
    ACCESS_TOKEN_MINUTES: int = 30

    UPLOAD_DIR: Path = BACKEND_DIR / "storage" / "uploads"
    MAX_UPLOAD_MB: int = 10

    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_BATCH_SIZE: int = 64
    MODEL_CACHE_DIR: Path = BACKEND_DIR / "storage" / "models"

    QDRANT_COLLECTION: str = "kb_bge_small_en_v1"
    QDRANT_UPSERT_BATCH: int = 256


    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_KEY_PREFIX: str = ""
    RATE_LIMIT_REDIS_URL: str | None = None
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_FAIL_OPEN: bool = True
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    RATE_LIMIT_DEFAULT_REQUESTS: int = 120
    RATE_LIMIT_LOGIN_REQUESTS: int = 10
    RATE_LIMIT_REGISTER_REQUESTS: int = 5
    RATE_LIMIT_CHAT_REQUESTS: int = 30
    INGEST_STALE_MINUTES: int = 30
    INGEST_REQUEUE_AFTER_MINUTES: int = 5

    REDIS_CACHE_URL: str = "redis://localhost:6379/1"
    QUERY_EMBEDDING_CACHE_TTL_SECONDS: int = 86400
    RETRIEVAL_CACHE_TTL_SECONDS: int = 1800

    SEMANTIC_ANSWER_CACHE_ENABLED: bool = False
    SEMANTIC_ANSWER_CACHE_COLLECTION: str = "supportai_answer_cache_v1"
    SEMANTIC_ANSWER_CACHE_TTL_SECONDS: int = 900
    SEMANTIC_ANSWER_CACHE_SIMILARITY_THRESHOLD: float = 0.97
    SEMANTIC_ANSWER_CACHE_CANDIDATES: int = 5
    SEMANTIC_ANSWER_CACHE_CLEANUP_INTERVAL_SECONDS: int = 300

    RETRIEVAL_RERANKER_ENABLED: bool = False
    RETRIEVAL_RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    GROQ_API_KEY: SecretStr | None = None
    GEMINI_API_KEY: SecretStr | None = None

    LANGFUSE_PUBLIC_KEY: SecretStr | None = None
    LANGFUSE_SECRET_KEY: SecretStr | None = None
    LANGFUSE_BASE_URL: str = "https://cloud.langfuse.com"

    GRAFANA_URL: str = "http://localhost:3000"
    GRAFANA_PUBLIC_URL: str | None = None
    GRAFANA_API_TOKEN: SecretStr | None = None

    SHOP_CURRENCY: str = "INR"
    STAFF_APPROVAL_LIMIT: Decimal = Decimal("5000.00")
    DEFAULT_REFUND_WINDOW_DAYS: int = 30
    SEED_DEMO_PASSWORD: SecretStr | None = None
    BUSINESS_TOOL_TIMEOUT_SECONDS: float = 10.0
    BUSINESS_TOOL_MAX_RETRIES: int = 2

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+asyncpg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_HOST,
            port=self.POSTGRES_PORT,
            database=self.POSTGRES_DB,
        )

    @property
    def sync_database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_HOST,
            port=self.POSTGRES_PORT,
            database=self.POSTGRES_DB,
        )


settings = Settings()
