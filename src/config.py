from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    db_dsn: str
    embedding_provider: str
    fastembed_model: str
    ollama_base_url: str
    ollama_embed_model: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    default_top_k: int
    retrieval_decay_lambda: float
    duplicate_similarity_threshold: float
    prune_age_days: int
    prune_importance_threshold: float


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        db_dsn=os.getenv("MEMORY_DB_DSN", "postgresql://postgres:postgres@127.0.0.1:5432/agentic_memory"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "fastembed"),
        fastembed_model=os.getenv("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "384")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1200")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
        default_top_k=int(os.getenv("DEFAULT_TOP_K", "10")),
        retrieval_decay_lambda=float(os.getenv("RETRIEVAL_DECAY_LAMBDA", "0.08")),
        duplicate_similarity_threshold=float(os.getenv("DUPLICATE_SIMILARITY_THRESHOLD", "0.92")),
        prune_age_days=int(os.getenv("PRUNE_AGE_DAYS", "7")),
        prune_importance_threshold=float(os.getenv("PRUNE_IMPORTANCE_THRESHOLD", "0.2")),
    )
