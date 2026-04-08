from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings
from src.db import MemoryDB


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n\n".join(parts)
    return json.dumps(content, ensure_ascii=True, sort_keys=True)


def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for message in messages:
        role = str(message.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        text = " ".join(_stringify_content(message.get("content", "")).replace("[[reply_to_current]]", "").split()).strip()
        if text:
            normalized.append({"role": role, "text": text})
    return normalized


def _helpful_response(messages: List[Dict[str, str]]) -> tuple[bool, Dict[str, Any]]:
    assistant_messages = [msg["text"] for msg in messages if msg["role"] == "assistant"]
    assistant_text = assistant_messages[-1] if assistant_messages else ""
    lowered = assistant_text.lower()
    negative_markers = ["i don't know", "not sure", "cannot", "can't", "error", "failed", "sorry"]
    helpful = bool(assistant_text) and len(assistant_text) >= 24 and not any(marker in lowered for marker in negative_markers)
    return helpful, {"assistant_text": assistant_text, "assistant_length": len(assistant_text)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply retrieval feedback after a response")
    parser.add_argument("--scope", required=True)
    parser.add_argument("--session-key", required=True)
    parser.add_argument("--input", help="JSON file path, otherwise stdin")
    args = parser.parse_args()

    raw = open(args.input, "r", encoding="utf-8").read() if args.input else sys.stdin.read()
    payload = json.loads(raw)
    messages = payload if isinstance(payload, list) else payload.get("messages", [])
    normalized = _normalize_messages(messages)

    settings = load_settings()
    db = MemoryDB(settings.db_dsn)

    with db.connect() as conn:
        event = db.get_latest_pending_retrieval_event(conn, args.scope, args.session_key)
        if not event:
            print(json.dumps({"status": "noop", "reason": "no_pending_event"}, ensure_ascii=True))
            return

        helpful, details = _helpful_response(normalized)
        db.apply_chunk_feedback(conn, event["chunk_ids"], helpful)
        db.apply_memory_feedback(conn, event["memory_ids"], helpful)
        db.finalize_retrieval_event(conn, event["id"], helpful, {"feedback": details})
        conn.commit()

    print(json.dumps({
        "status": "ok",
        "event_id": event["id"],
        "helpful": helpful,
        "chunk_ids": event["chunk_ids"],
        "memory_ids": event["memory_ids"],
    }, ensure_ascii=True))


if __name__ == "__main__":
    main()
