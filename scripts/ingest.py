from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunking import chunk_text
from src.config import load_settings
from src.db import MemoryDB
from src.embeddings import EmbeddingClient


def _iter_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file():
            yield path


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _ingest_one(
    db: MemoryDB,
    embedder: EmbeddingClient,
    memory_scope: str,
    source: str,
    title: str,
    text: str,
    settings,
    metadata: Dict,
) -> Tuple[int, int]:
    parts = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not parts:
        return 0, 0

    with db.connect() as conn:
        document_id = db.upsert_document(conn, memory_scope, source, title, metadata)
        rows: List[Tuple[str, int, List[float], Dict]] = []
        for idx, part in enumerate(parts):
            vec = embedder.embed(part)
            rows.append((part, idx, vec, {"len": len(part), **metadata}))
        inserted, _skipped = db.replace_document_chunks(
            conn,
            memory_scope,
            document_id,
            rows,
            duplicate_threshold=settings.duplicate_similarity_threshold,
        )
        conn.commit()
    return document_id, inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest text into OpenClaw memory store")
    parser.add_argument("--scope", required=True, help="Memory scope key. Example: telegram:group:123 or session:main")
    parser.add_argument("--source", required=True, help="Source label, e.g. conversation/docs/notes")
    parser.add_argument("--title", help="Title for single-file ingestion")
    parser.add_argument("--file", help="Path to a single text file")
    parser.add_argument("--dir", dest="directory", help="Directory to ingest recursively")
    parser.add_argument("--metadata", default="{}", help="JSON metadata")
    args = parser.parse_args()

    if not args.file and not args.directory:
        raise SystemExit("Provide --file or --dir")

    settings = load_settings()
    db = MemoryDB(settings.db_dsn)
    embedder = EmbeddingClient(
        settings.embedding_provider,
        settings.fastembed_model,
        settings.ollama_base_url,
        settings.ollama_embed_model,
    )
    metadata = json.loads(args.metadata)

    total_docs = 0
    total_chunks = 0

    if args.file:
        path = Path(args.file)
        title = args.title or path.name
        doc_id, chunk_count = _ingest_one(
            db,
            embedder,
            args.scope,
            args.source,
            title,
            _read_text(path),
            settings,
            metadata,
        )
        if doc_id:
            total_docs += 1
            total_chunks += chunk_count
            print(f"Ingested document={doc_id} title={title} chunks={chunk_count}")

    if args.directory:
        for path in _iter_files(Path(args.directory)):
            title = str(path.relative_to(Path(args.directory)))
            doc_id, chunk_count = _ingest_one(
                db,
                embedder,
                args.scope,
                args.source,
                title,
                _read_text(path),
                settings,
                {**metadata, "path": str(path)},
            )
            if doc_id:
                total_docs += 1
                total_chunks += chunk_count
                print(f"Ingested document={doc_id} title={title} chunks={chunk_count}")

    print(f"Done. docs={total_docs} chunks={total_chunks}")


if __name__ == "__main__":
    main()
