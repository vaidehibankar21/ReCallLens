"""Centralized configuration loaded from environment / .env file."""

from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str

    # Paths
    chroma_path: str = "chroma_db"
    data_file: str = "data/cpsc_recalls.json"
    golden_dataset: str = "data/golden_dataset.json"
    checkpoint_db: str = "recalllens_checkpoints.db"

    # Agent behaviour
    max_retrieval_retries: int = 2
    retrieval_top_k: int = 5
    gemini_model: str = "gemini-2.5-flash"


@lru_cache
def get_settings() -> Settings:
    return Settings()
