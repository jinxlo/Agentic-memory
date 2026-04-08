from __future__ import annotations

import re
from typing import Dict, List, Tuple


RULES: List[Tuple[str, str, float]] = [
    (r"\bwe decided\b|\bdecision\b|\bfinal choice\b|\bgoing with\b|\bwill use\b|\bchose\b", "decision", 0.9),
    (r"\bprefer\b|\bprefers\b|\bpreference\b|\busually use\b|\balways use\b|\blikes\b", "preference", 0.85),
    (r"\bis\b|\bare\b|\bwas\b|\bwere\b|\bhas\b|\bhave\b|\buses\b|\bconfigured\b|\bset to\b", "fact", 0.8),
]


def classify_memory(text: str) -> Tuple[str, float]:
    lower = text.lower()
    for pattern, kind, importance in RULES:
        if re.search(pattern, lower):
            return kind, importance
    return "fact", 0.8


def _sentence_candidates(text: str) -> List[str]:
    compact = " ".join(text.split())
    if not compact:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\s*[;•]\s*", compact)
    return [part.strip(" -") for part in parts if part and part.strip()]


def _looks_stable(sentence: str) -> bool:
    if len(sentence) < 24 or len(sentence) > 280:
        return False
    lowered = sentence.lower()
    if lowered.startswith("[") or lowered.startswith("tool_"):
        return False
    if "http://" in lowered or "https://" in lowered:
        return True
    if re.search(r"`[^`]+`", sentence):
        return True
    if re.search(r"\b[a-zA-Z0-9_./:-]*\d[a-zA-Z0-9_./:-]*\b", sentence):
        return True
    return bool(re.search(r"\b(is|are|was|were|has|have|uses|configured|set to|prefer|prefers|likes|decided|will use)\b", lowered))


def extract_structured_memories(text: str) -> List[Dict[str, object]]:
    extracted: List[Dict[str, object]] = []
    seen: set[str] = set()
    for sentence in _sentence_candidates(text):
        if not _looks_stable(sentence):
            continue
        kind, importance = classify_memory(sentence)
        key = re.sub(r"\s+", " ", sentence.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        extracted.append({"kind": kind, "content": sentence, "importance": importance})
        if len(extracted) >= 3:
            break
    return extracted
