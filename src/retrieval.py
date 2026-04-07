from __future__ import annotations

from typing import Dict, List


def _keyword_score(query: str, content: str) -> float:
    q_terms = {t for t in query.lower().split() if len(t) > 2}
    if not q_terms:
        return 0.0
    haystack = content.lower()
    hits = sum(1 for term in q_terms if term in haystack)
    return hits / max(len(q_terms), 1)


def _noise_penalty(row: Dict) -> float:
    content = str(row.get("content") or "")
    metadata = row.get("metadata") or {}
    role = str(metadata.get("role") or "").strip().lower()

    penalty = 0.0
    lowered = content.lower()
    if "[tool_result]" in lowered or "[tool_call:" in lowered:
        penalty += 0.30
    if role and role not in {"user", "assistant"}:
        penalty += 0.20
    if lowered.startswith("⚙") or lowered.startswith("compaction"):
        penalty += 0.15
    return penalty


def rerank_chunks(query: str, rows: List[Dict], top_k: int) -> List[Dict]:
    rescored: List[Dict] = []
    for row in rows:
        semantic = 1.0 - float(row["distance"])
        lexical = _keyword_score(query, row["content"])
        row["score"] = (semantic * 0.80) + (lexical * 0.20) - _noise_penalty(row)
        rescored.append(row)
    rescored.sort(key=lambda item: item["score"], reverse=True)
    return rescored[:top_k]


def candidate_limit(top_k: int) -> int:
    return max(top_k, min(top_k * 4, 40))
