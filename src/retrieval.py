from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Dict, List


def _parse_timestamp(value) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _clamp(value: float, floor: float = 0.0, ceiling: float = 1.0) -> float:
    return max(floor, min(ceiling, value))


def _decay_factor(age_days: float, decay_lambda: float) -> float:
    return math.exp(-decay_lambda * max(age_days, 0.0))


def _access_frequency(access_count: int) -> float:
    if access_count <= 0:
        return 0.0
    return _clamp(math.log(access_count + 1.0) / math.log(11.0))


def _age_days(row: Dict, *, now: datetime) -> float:
    timestamp = _parse_timestamp(row.get("last_accessed") or row.get("last_accessed_at") or row.get("created_at"))
    if timestamp is None:
        return 9999.0
    return max((now - timestamp.astimezone(timezone.utc)).total_seconds() / 86400.0, 0.0)


def _score_components(row: Dict, *, decay_lambda: float) -> Dict[str, float]:
    now = datetime.now(timezone.utc)
    semantic_similarity = _clamp(1.0 - float(row.get("distance", 1.0)))
    age_days = _age_days(row, now=now)
    recency_score = _decay_factor(age_days, decay_lambda)
    pinned = bool(row.get("pinned"))
    raw_importance = float(row.get("importance", 0.5))
    adjusted_importance = raw_importance if pinned else _clamp(raw_importance * recency_score)
    access_frequency = _access_frequency(int(row.get("access_count", 0) or 0))
    final = (
        (semantic_similarity * 0.6)
        + (recency_score * 0.2)
        + (adjusted_importance * 0.1)
        + (access_frequency * 0.1)
    ) - _noise_penalty(row)
    if pinned:
        final += 0.15
    return {
        "semantic_similarity": semantic_similarity,
        "recency_score": recency_score,
        "importance": adjusted_importance,
        "raw_importance": raw_importance,
        "access_frequency": access_frequency,
        "age_days": age_days,
        "final": final,
    }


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


def _finalize_ranked(rows: List[Dict], top_k: int) -> List[Dict]:
    pinned_rows = [row for row in rows if row.get("pinned")]
    unpinned_rows = [row for row in rows if not row.get("pinned")]
    pinned_rows.sort(key=lambda item: item["score"], reverse=True)
    unpinned_rows.sort(key=lambda item: item["score"], reverse=True)
    return pinned_rows + unpinned_rows[:top_k]


def rerank_chunks(query: str, rows: List[Dict], top_k: int, *, decay_lambda: float = 0.08) -> List[Dict]:
    rescored: List[Dict] = []
    for row in rows:
        components = _score_components(row, decay_lambda=decay_lambda)
        row["score"] = components["final"]
        row["debug"] = components
        rescored.append(row)
    return _finalize_ranked(rescored, top_k)


def rerank_memories(rows: List[Dict], top_k: int, *, decay_lambda: float = 0.08) -> List[Dict]:
    rescored: List[Dict] = []
    for row in rows:
        components = _score_components(row, decay_lambda=decay_lambda)
        row["score"] = components["final"]
        row["debug"] = components
        rescored.append(row)
    return _finalize_ranked(rescored, top_k)


def candidate_limit(top_k: int) -> int:
    return max(top_k, min(top_k * 4, 40))
