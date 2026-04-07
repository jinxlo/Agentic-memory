from __future__ import annotations

from typing import List


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []

    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")

    chunks: List[str] = []
    start = 0
    n = len(normalized)
    step = chunk_size - overlap

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            boundary = normalized.rfind(" ", start, end)
            if boundary > start + int(chunk_size * 0.6):
                end = boundary
        part = normalized[start:end].strip()
        if part:
            chunks.append(part)
        if end >= n:
            break
        start = max(end - overlap, start + step)

    return chunks
