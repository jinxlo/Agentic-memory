from __future__ import annotations


def build_memory_scope(channel: str, conversation_id: str, session_id: str | None = None) -> str:
    channel_part = channel.strip().lower()
    conv_part = conversation_id.strip()
    if not channel_part or not conv_part:
        raise ValueError("channel and conversation_id are required")
    if session_id and session_id.strip():
        return f"{channel_part}:{conv_part}:{session_id.strip()}"
    return f"{channel_part}:{conv_part}"
