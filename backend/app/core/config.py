from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]   # E:\SupportAI


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    APP_NAME: str = "SupportAI"
    ENVIRONMENT: str = "development"

    QDRANT_URL: str
    QDRANT_API_KEY: str


settings = Settings()