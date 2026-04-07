from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings
from src.db import MemoryDB
from src.embeddings import EmbeddingClient
from src.retrieval import candidate_limit, rerank_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build memory context block for an agent prompt")
    parser.add_argument("--scope", required=True, help="Memory scope key")
    parser.add_argument("--query", required=True, help="User message/query")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--include-memories", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    db = MemoryDB(settings.db_dsn)
    embedder = EmbeddingClient(
        settings.embedding_provider,
        settings.fastembed_model,
        settings.ollama_base_url,
        settings.ollama_embed_model,
    )

    qvec = embedder.embed(args.query)
    with db.connect() as conn:
        chunks = db.retrieve_chunks(conn, args.scope, qvec, candidate_limit(args.top_k))
        chunks = rerank_chunks(args.query, chunks, args.top_k)
        memories = db.retrieve_memories(conn, args.scope, qvec, max(3, args.top_k // 2)) if args.include_memories else []

    lines = ["MEMORY_CONTEXT_START", f"scope={args.scope}"]

    if chunks:
        lines.append("recent_semantic_matches:")
        for i, c in enumerate(chunks, start=1):
            lines.append(f"- [{i}] ({c['source']}/{c['title']}) {c['content']}")

    if memories:
        lines.append("curated_memories:")
        for i, m in enumerate(memories, start=1):
            lines.append(f"- [{i}] ({m['kind']}, importance={m['importance']:.2f}) {m['content']}")

    lines.append("MEMORY_CONTEXT_END")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
