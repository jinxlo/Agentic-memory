from __future__ import annotations

import argparse
import re
from typing import List, Tuple
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings
from src.db import MemoryDB
from src.embeddings import EmbeddingClient


RULES: List[Tuple[str, str, float]] = [
    (r"\bwe decided\b|\bdecision\b|\bfinal choice\b", "decision", 0.85),
    (r"\bprefer\b|\bpreference\b|\busually use\b", "preference", 0.80),
    (r"\btodo\b|\bnext step\b|\bneed to\b", "todo", 0.70),
]


def classify(text: str) -> Tuple[str, float]:
    lower = text.lower()
    for pattern, kind, importance in RULES:
        if re.search(pattern, lower):
            return kind, importance
    return "fact", 0.60


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate durable memories from recent chunks")
    parser.add_argument("--scope", required=True, help="Memory scope key")
    parser.add_argument("--source", help="Optional source filter")
    parser.add_argument("--limit", type=int, default=200, help="How many recent chunks to inspect")
    parser.add_argument("--min-len", type=int, default=90, help="Minimum text length for candidate")
    args = parser.parse_args()

    settings = load_settings()
    db = MemoryDB(settings.db_dsn)
    embedder = EmbeddingClient(
        settings.embedding_provider,
        settings.fastembed_model,
        settings.ollama_base_url,
        settings.ollama_embed_model,
    )

    created = 0
    with db.connect() as conn:
        rows = db.list_recent_chunks(conn, args.scope, args.source, args.limit)
        for row in rows:
            text = row["content"].strip()
            if len(text) < args.min_len:
                continue

            kind, importance = classify(text)

            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT 1 FROM memories
                    WHERE memory_scope = %s AND kind = %s AND content = %s
                    LIMIT 1
                    """,
                    (args.scope, kind, text),
                )
                exists = cur.fetchone() is not None
            if exists:
                continue

            vec = embedder.embed(text)
            db.add_memory(
                conn,
                memory_scope=args.scope,
                kind=kind,
                content=text,
                embedding=vec,
                importance=importance,
                metadata={"from_chunk_id": row["id"], "source": row["source"], "title": row["title"]},
            )
            created += 1

        conn.commit()

    print(f"Curated memories created: {created}")


if __name__ == "__main__":
    main()
