from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunking import chunk_text
from src.config import load_settings
from src.db import MemoryDB
from src.embeddings import EmbeddingClient
from src.enrichment import extract_structured_memories


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif item_type == "thinking" and isinstance(item.get("thinking"), str):
                parts.append(f"[thinking]\n{item['thinking']}")
        return "\n\n".join(p for p in parts if p.strip())
    return json.dumps(content, ensure_ascii=True, sort_keys=True)


def _sanitize_transcript_text(text: str) -> str:
    cleaned = (
        text.replace("[[reply_to_current]]", "")
        .replace("[[reply_to_message]]", "")
        .strip()
    )
    cleaned = re.sub(r"^System:\s*\[[^\]]+\]\s*Compacted[^\n]*\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^Sender \(untrusted metadata\):\s*```(?:json)?\s*[\s\S]*?```\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned, flags=re.UNICODE)
    return cleaned.strip()


def _strip_sender_metadata(text: str) -> str:
    prefix = "Sender (untrusted metadata):"
    if not text.startswith(prefix):
        return text
    fence = "```"
    first_fence = text.find(fence, len(prefix))
    if first_fence == -1:
        return text
    second_fence = text.find(fence, first_fence + len(fence))
    if second_fence == -1:
        return text
    return text[second_fence + len(fence):].strip()


def _normalize_message(msg: Dict[str, Any]) -> Dict[str, Any] | None:
    role = str(msg.get("role") or "").strip().lower()
    if role not in {"user", "assistant"}:
        return None
    text = _sanitize_transcript_text(_strip_sender_metadata(_stringify_content(msg.get("content", "")).strip()))
    if text.startswith("⚙") or text.startswith("Compaction"):
        return None
    if not text:
        return None
    return {
        "role": role,
        "text": text,
        "timestamp": msg.get("timestamp"),
        "id": msg.get("id"),
        "message_id": msg.get("messageId"),
    }


def _message_identity(msg: Dict[str, Any], fallback_idx: int) -> str:
    for key in ("id", "message_id", "timestamp"):
        value = msg.get(key)
        if value is None:
            continue
        token = str(value).strip()
        if token:
            return token
    return f"idx-{fallback_idx}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a batch of transcript messages")
    parser.add_argument("--scope", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--session-key", required=True)
    parser.add_argument("--input", help="JSON file path, otherwise stdin")
    args = parser.parse_args()

    raw = open(args.input, "r", encoding="utf-8").read() if args.input else sys.stdin.read()
    payload = json.loads(raw)
    messages = payload if isinstance(payload, list) else payload.get("messages", [])
    normalized = [entry for msg in messages if (entry := _normalize_message(msg))]
    if not normalized:
        print("No messages to ingest.")
        return

    settings = load_settings()
    db = MemoryDB(settings.db_dsn)
    embedder = EmbeddingClient(
        settings.embedding_provider,
        settings.fastembed_model,
        settings.ollama_base_url,
        settings.ollama_embed_model,
    )

    total_chunks = 0
    with db.connect() as conn:
        for idx, msg in enumerate(normalized):
            title = f"{args.session_id}:{msg['role']}:{_message_identity(msg, idx)}"
            meta = {
                "session_id": args.session_id,
                "session_key": args.session_key,
                "role": msg["role"],
                "message_id": msg.get("message_id"),
                "entry_id": msg.get("id"),
                "message_timestamp": msg.get("timestamp"),
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
            doc_id = db.upsert_document(conn, args.scope, "session_message", title, meta)
            parts = chunk_text(msg["text"], settings.chunk_size, settings.chunk_overlap)
            rows = []
            for chunk_idx, part in enumerate(parts):
                rows.append((part, chunk_idx, embedder.embed(part), meta))
            inserted, skipped = db.replace_document_chunks(
                conn,
                args.scope,
                doc_id,
                rows,
                duplicate_threshold=settings.duplicate_similarity_threshold,
            )
            total_chunks += inserted
            meta["skipped_duplicate_chunks"] = skipped

            for candidate in extract_structured_memories(msg["text"]):
                candidate_meta = {
                    **meta,
                    "from_document_id": doc_id,
                    "kind": candidate["kind"],
                }
                db.upsert_memory(
                    conn,
                    memory_scope=args.scope,
                    kind=str(candidate["kind"]),
                    content=str(candidate["content"]),
                    embedding=embedder.embed(str(candidate["content"])),
                    importance=max(float(candidate["importance"]), 0.8),
                    metadata=candidate_meta,
                    duplicate_threshold=settings.duplicate_similarity_threshold,
                )
        conn.commit()

    print(f"Ingested messages={len(normalized)} chunks={total_chunks}")


if __name__ == "__main__":
    main()
