"""
Application configuration using environment variables.
Supports .env file for local development.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Configuration
    app_name: str = "AI/ML Chatbot"
    debug: bool = False

    # Model Configuration
    llm_model: str = "google/flan-t5-base"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    sentiment_model: str = "distilbert-base-uncased-finetuned-sst-2-english"

    # Generation Parameters
    max_new_tokens: int = 150
    min_new_tokens: int = 10
    temperature: float = 0.7

    # Memory Configuration
    memory_window_size: int = 5  # Number of past exchanges to consider
    faiss_similarity_threshold: float = 0.5  # Min similarity for context retrieval

    # CORS
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:3000", "null"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"  # Ignore extra env vars


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance for efficient access."""
    return Settings()
