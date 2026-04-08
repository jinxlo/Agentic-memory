from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunking import chunk_text
from src.config import load_settings
from src.db import MemoryDB
from src.embeddings import EmbeddingClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest one chat turn into scoped memory")
    parser.add_argument("--scope", required=True, help="Memory scope key")
    parser.add_argument("--conversation-id", required=True)
    parser.add_argument("--turn-id", required=True)
    parser.add_argument("--role", required=True, choices=["user", "assistant", "system", "tool"])
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    settings = load_settings()
    db = MemoryDB(settings.db_dsn)
    embedder = EmbeddingClient(
        settings.embedding_provider,
        settings.fastembed_model,
        settings.ollama_base_url,
        settings.ollama_embed_model,
    )

    text = args.text.strip()
    parts = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not parts:
        print("No content to ingest.")
        return

    title = f"{args.conversation_id}:{args.turn_id}"
    meta = {
        "conversation_id": args.conversation_id,
        "turn_id": args.turn_id,
        "role": args.role,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }

    with db.connect() as conn:
        doc_id = db.upsert_document(conn, args.scope, "conversation_turn", title, meta)
        rows = []
        for idx, part in enumerate(parts):
            vec = embedder.embed(part)
            rows.append((part, idx, vec, meta))
        inserted, skipped = db.replace_document_chunks(
            conn,
            args.scope,
            doc_id,
            rows,
            duplicate_threshold=settings.duplicate_similarity_threshold,
        )
        conn.commit()

    print(f"Ingested turn doc_id={doc_id} chunks={inserted} skipped_duplicates={skipped}")


if __name__ == "__main__":
    main()
