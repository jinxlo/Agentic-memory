from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings
from src.db import MemoryDB
from src.embeddings import EmbeddingClient
from src.retrieval import candidate_limit, rerank_chunks, rerank_memories


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve semantic memory context")
    parser.add_argument("--scope", required=True, help="Memory scope key")
    parser.add_argument("--query", required=True, help="Query text")
    parser.add_argument("--top-k", type=int, help="Top results")
    parser.add_argument("--source", help="Optional source filter")
    parser.add_argument("--include-memories", action="store_true", help="Also search curated memories")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    parser.add_argument("--debug", action="store_true", help="Emit per-result scoring details")
    args = parser.parse_args()

    settings = load_settings()
    db = MemoryDB(settings.db_dsn)
    embedder = EmbeddingClient(
        settings.embedding_provider,
        settings.fastembed_model,
        settings.ollama_base_url,
        settings.ollama_embed_model,
    )
    top_k = args.top_k or settings.default_top_k

    qvec = embedder.embed(args.query)
    with db.connect() as conn:
        chunks = db.retrieve_chunks(conn, args.scope, qvec, candidate_limit(top_k), source=args.source)
        chunks = rerank_chunks(args.query, chunks, top_k, decay_lambda=settings.retrieval_decay_lambda)

        memories = []
        if args.include_memories:
            memories = db.retrieve_memories(conn, args.scope, qvec, max(3, top_k // 2))
            memories = rerank_memories(memories, max(3, top_k // 2), decay_lambda=settings.retrieval_decay_lambda)
            if memories:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE memories SET last_accessed_at = NOW() WHERE id = ANY(%s)",
                        ([m["id"] for m in memories],),
                    )
                conn.commit()

    payload = {
        "scope": args.scope,
        "query": args.query,
        "chunks": chunks,
        "memories": memories,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=True, indent=2, default=str))
        return

    print(f"Scope: {args.scope}")
    print(f"Query: {args.query}")
    print("\nTop chunk matches:")
    for i, c in enumerate(chunks, start=1):
        print(f"{i}. [{c['source']}/{c['title']}] score={c['score']:.4f}")
        print(f"   {c['content'][:260]}")
        if args.debug:
            dbg = c["debug"]
            print(f"   semantic={dbg['semantic_similarity']:.4f} recency={dbg['recency_score']:.4f} importance={dbg['importance']:.4f} access={dbg['access_frequency']:.4f} age_days={dbg['age_days']:.2f} pinned={bool(c.get('pinned'))}")

    if memories:
        print("\nCurated memories:")
        for i, m in enumerate(memories, start=1):
            print(f"{i}. ({m['kind']}, importance={m['importance']:.2f}) {m['content'][:260]}")
            if args.debug:
                dbg = m["debug"]
                print(f"   semantic={dbg['semantic_similarity']:.4f} recency={dbg['recency_score']:.4f} importance={dbg['importance']:.4f} access={dbg['access_frequency']:.4f} age_days={dbg['age_days']:.2f} pinned={bool(m.get('pinned'))}")


if __name__ == "__main__":
    main()
