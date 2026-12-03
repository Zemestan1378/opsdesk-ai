
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # Application
    app_name: str = "OpsDesk AI"
    app_version: str = "0.1.0"

    # Ollama LLM
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"

    # Multilingual Embedding Model
    embedding_model: str = (
        "sentence-transformers/"
        "paraphrase-multilingual-MiniLM-L12-v2"
    )

    # Storage directories
    chroma_persist_dir: str = "./data/chroma"
    knowledge_base_dir: str = "./data/knowledge_base"

    # SQLite database
    database_url: str = "sqlite:///./data/opsdesk.db"

    # RAG configuration
    chunk_size: int = 700
    chunk_overlap: int = 100
    top_k: int = 4

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_dir)

    @property
    def knowledge_base_path(self) -> Path:
        return Path(self.knowledge_base_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()
