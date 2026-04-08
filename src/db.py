from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import psycopg
from psycopg.types.json import Json


def _json(value: Dict[str, Any]) -> Json:
    return Json(value)


def _vector_literal(values: List[float]) -> str:
    return "[" + ",".join(f"{float(v):.12g}" for v in values) + "]"


class MemoryDB:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    @contextmanager
    def connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self.dsn) as conn:
            conn.autocommit = False
            yield conn

    def upsert_document(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        source: str,
        title: str,
        metadata: Dict[str, Any],
    ) -> int:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents(memory_scope, source, title, metadata)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (memory_scope, source, title)
                DO UPDATE SET metadata = EXCLUDED.metadata, updated_at = NOW()
                RETURNING id
                """,
                (memory_scope, source, title, _json(metadata)),
            )
            return int(cur.fetchone()[0])

    def replace_document_chunks(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        document_id: int,
        chunks: Sequence[Tuple[Any, ...]],
        duplicate_threshold: float = 0.92,
    ) -> Tuple[int, int]:
        inserted = 0
        skipped = 0

        def normalize_chunk(item: Tuple[Any, ...]) -> Tuple[str, int, List[float], Dict[str, Any], float, bool]:
            if len(item) == 4:
                content, idx, embedding, metadata = item
                meta = dict(metadata)
                return str(content), int(idx), list(embedding), meta, float(meta.get("importance", 0.5)), bool(meta.get("pinned", False))
            if len(item) == 6:
                content, idx, embedding, metadata, importance, pinned = item
                return str(content), int(idx), list(embedding), dict(metadata), float(importance), bool(pinned)
            raise ValueError(f"unsupported chunk tuple shape: {len(item)}")

        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            for item in chunks:
                content, idx, embedding, metadata, importance, pinned = normalize_chunk(item)
                duplicate = self.find_similar_chunk(
                    conn,
                    memory_scope,
                    embedding,
                    threshold=duplicate_threshold,
                    exclude_document_id=document_id,
                )
                if duplicate:
                    skipped += 1
                    continue
                cur.execute(
                    """
                    INSERT INTO chunks(document_id, content, chunk_index, embedding, metadata, importance, pinned)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (document_id, content, idx, _vector_literal(embedding), _json(metadata), importance, pinned),
                )
                inserted += 1
        return inserted, skipped

    def find_similar_chunk(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        embedding: List[float],
        threshold: float,
        exclude_document_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        sql = """
            SELECT c.id, c.document_id, c.content, 1 - (c.embedding <=> %s::vector) AS similarity
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.memory_scope = %s
        """
        params: List[Any] = [_vector_literal(embedding), memory_scope]
        if exclude_document_id is not None:
            sql += " AND c.document_id <> %s"
            params.append(exclude_document_id)
        sql += " ORDER BY c.embedding <=> %s::vector ASC LIMIT 1"
        params.append(_vector_literal(embedding))
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
        if not row:
            return None
        similarity = float(row[3])
        if similarity < threshold:
            return None
        return {"id": row[0], "document_id": row[1], "content": row[2], "similarity": similarity}

    def retrieve_chunks(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        query_embedding: List[float],
        top_k: int,
        source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        base_sql = """
            SELECT c.id, c.content, c.metadata, d.source, d.title,
                   c.embedding <=> %s::vector AS distance,
                   c.importance, c.access_count, c.last_accessed, c.created_at, c.pinned
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.memory_scope = %s
        """
        query_vector = _vector_literal(query_embedding)
        params: List[Any] = [query_vector, memory_scope]
        if source:
            base_sql += " AND d.source = %s"
            params.append(source)
        base_sql += " ORDER BY c.embedding <=> %s::vector LIMIT %s"
        params.extend([query_vector, top_k])

        with conn.cursor() as cur:
            cur.execute(base_sql, params)
            rows = list(cur.fetchall())
            cur.execute(
                """
                SELECT c.id, c.content, c.metadata, d.source, d.title,
                       c.embedding <=> %s::vector AS distance,
                       c.importance, c.access_count, c.last_accessed, c.created_at, c.pinned
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.memory_scope = %s AND c.pinned = TRUE
                """
                + (" AND d.source = %s" if source else ""),
                [_vector_literal(query_embedding), memory_scope, *( [source] if source else [])],
            )
            rows.extend(cur.fetchall())

        out: List[Dict[str, Any]] = []
        seen: set[int] = set()
        for row in rows:
            if int(row[0]) in seen:
                continue
            seen.add(int(row[0]))
            out.append(
                {
                    "id": row[0],
                    "content": row[1],
                    "metadata": row[2],
                    "source": row[3],
                    "title": row[4],
                    "distance": float(row[5]),
                    "importance": float(row[6]),
                    "access_count": int(row[7]),
                    "last_accessed": row[8],
                    "created_at": row[9],
                    "pinned": bool(row[10]),
                }
            )
        return out

    def upsert_memory(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        kind: str,
        content: str,
        embedding: List[float],
        importance: float,
        metadata: Dict[str, Any],
        duplicate_threshold: float = 0.92,
        pinned: bool = False,
    ) -> int:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, 1 - (embedding <=> %s::vector) AS similarity
                FROM memories
                WHERE memory_scope = %s AND kind = %s
                ORDER BY embedding <=> %s::vector ASC
                LIMIT 1
                """,
                (_vector_literal(embedding), memory_scope, kind, _vector_literal(embedding)),
            )
            existing = cur.fetchone()
            if existing and float(existing[1]) >= duplicate_threshold:
                cur.execute(
                    """
                    UPDATE memories
                    SET importance = GREATEST(importance, %s),
                        pinned = pinned OR %s,
                        updated_at = NOW(),
                        metadata = metadata || (%s)::jsonb
                    WHERE id = %s
                    RETURNING id
                    """,
                    (importance, pinned, _json(metadata), int(existing[0])),
                )
                return int(cur.fetchone()[0])
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memories(memory_scope, kind, content, embedding, importance, metadata, pinned)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (memory_scope, kind, content, _vector_literal(embedding), importance, _json(metadata), pinned),
            )
            return int(cur.fetchone()[0])

    def retrieve_memories(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        query_embedding: List[float],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, kind, content, importance, metadata,
                       access_count, last_accessed_at, created_at, pinned,
                       embedding <=> %s::vector AS distance
                FROM memories
                WHERE memory_scope = %s
                ORDER BY (embedding <=> %s::vector) ASC, importance DESC
                LIMIT %s
                """,
                (_vector_literal(query_embedding), memory_scope, _vector_literal(query_embedding), top_k),
            )
            rows = list(cur.fetchall())
            cur.execute(
                """
                SELECT id, kind, content, importance, metadata,
                       access_count, last_accessed_at, created_at, pinned,
                       embedding <=> %s::vector AS distance
                FROM memories
                WHERE memory_scope = %s AND pinned = TRUE
                """,
                (_vector_literal(query_embedding), memory_scope),
            )
            rows.extend(cur.fetchall())

        out: List[Dict[str, Any]] = []
        seen: set[int] = set()
        for row in rows:
            if int(row[0]) in seen:
                continue
            seen.add(int(row[0]))
            out.append(
                {
                    "id": row[0],
                    "kind": row[1],
                    "content": row[2],
                    "importance": float(row[3]),
                    "metadata": row[4],
                    "access_count": int(row[5]),
                    "last_accessed_at": row[6],
                    "created_at": row[7],
                    "pinned": bool(row[8]),
                    "distance": float(row[9]),
                }
            )
        return out

    def record_retrieval_event(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        session_id: str,
        session_key: str,
        query: str,
        chunk_ids: Sequence[int],
        memory_ids: Sequence[int],
        metadata: Dict[str, Any],
    ) -> int:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO retrieval_events(memory_scope, session_id, session_key, query, chunk_ids, memory_ids, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (memory_scope, session_id, session_key, query, list(chunk_ids), list(memory_ids), _json(metadata)),
            )
            return int(cur.fetchone()[0])

    def get_latest_pending_retrieval_event(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        session_key: str,
    ) -> Optional[Dict[str, Any]]:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, chunk_ids, memory_ids, metadata, query
                FROM retrieval_events
                WHERE memory_scope = %s AND session_key = %s AND evaluated_at IS NULL
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (memory_scope, session_key),
            )
            row = cur.fetchone()
        if not row:
            return None
        return {
            "id": int(row[0]),
            "chunk_ids": list(row[1] or []),
            "memory_ids": list(row[2] or []),
            "metadata": row[3] or {},
            "query": row[4],
        }

    def finalize_retrieval_event(
        self,
        conn: psycopg.Connection,
        event_id: int,
        was_helpful: bool,
        metadata: Dict[str, Any],
    ) -> None:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE retrieval_events
                SET was_helpful = %s,
                    evaluated_at = NOW(),
                    metadata = metadata || (%s)::jsonb
                WHERE id = %s
                """,
                (was_helpful, _json(metadata), event_id),
            )

    def apply_chunk_feedback(self, conn: psycopg.Connection, chunk_ids: Sequence[int], helpful: bool) -> None:
        if not chunk_ids:
            return
        delta = 0.1 if helpful else -0.05
        with conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE chunks
                SET importance = GREATEST(0.0, LEAST(1.0, importance + ({delta}))),
                    access_count = access_count + CASE WHEN %s THEN 1 ELSE 0 END,
                    last_accessed = CASE WHEN %s THEN NOW() ELSE last_accessed END
                WHERE id = ANY(%s)
                """,
                (helpful, helpful, list(chunk_ids)),
            )

    def apply_memory_feedback(self, conn: psycopg.Connection, memory_ids: Sequence[int], helpful: bool) -> None:
        if not memory_ids:
            return
        delta = 0.1 if helpful else -0.05
        with conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE memories
                SET importance = GREATEST(0.0, LEAST(1.0, importance + ({delta}))),
                    access_count = access_count + CASE WHEN %s THEN 1 ELSE 0 END,
                    last_accessed_at = CASE WHEN %s THEN NOW() ELSE last_accessed_at END,
                    updated_at = NOW()
                WHERE id = ANY(%s)
                """,
                (helpful, helpful, list(memory_ids)),
            )

    def archive_stale_chunks(
        self,
        conn: psycopg.Connection,
        older_than_days: int,
        importance_threshold: float,
        limit: int,
        memory_scope: Optional[str] = None,
    ) -> int:
        filters = ["c.pinned = FALSE", "c.importance < %s", "c.access_count = 0", "c.created_at < NOW() - (%s || ' days')::interval"]
        params: List[Any] = [importance_threshold, str(older_than_days)]
        if memory_scope:
            filters.append("d.memory_scope = %s")
            params.append(memory_scope)
        params.append(limit)
        sql = f"""
            WITH candidates AS (
                SELECT c.id, c.document_id, d.memory_scope, d.source, d.title, c.content, c.chunk_index,
                       c.metadata, c.importance, c.access_count, c.last_accessed, c.pinned, c.created_at
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE {' AND '.join(filters)}
                ORDER BY c.created_at ASC
                LIMIT %s
            ), archived AS (
                INSERT INTO archived_chunks(
                    original_chunk_id, document_id, memory_scope, source, title, content, chunk_index,
                    metadata, importance, access_count, last_accessed, pinned, created_at, archive_reason
                )
                SELECT id, document_id, memory_scope, source, title, content, chunk_index,
                       metadata, importance, access_count, last_accessed, pinned, created_at, 'pruned'
                FROM candidates
                RETURNING original_chunk_id
            )
            DELETE FROM chunks
            WHERE id IN (SELECT original_chunk_id FROM archived)
            RETURNING id
        """
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return len(rows)

    def set_pinned(self, conn: psycopg.Connection, target_kind: str, row_id: int, pinned: bool) -> None:
        table = {"chunk": "chunks", "memory": "memories"}.get(target_kind)
        if not table:
            raise ValueError(f"unsupported target kind: {target_kind}")
        with conn.cursor() as cur:
            cur.execute(f"UPDATE {table} SET pinned = %s WHERE id = %s", (pinned, row_id))

    def list_recent_chunks(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        source: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        sql = """
            SELECT c.id, c.content, d.source, d.title, c.metadata
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.memory_scope = %s
        """
        params: List[Any] = [memory_scope]
        if source:
            sql += " AND d.source = %s"
            params.append(source)
        sql += " ORDER BY c.id DESC LIMIT %s"
        params.append(limit)

        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        return [
            {
                "id": row[0],
                "content": row[1],
                "source": row[2],
                "title": row[3],
                "metadata": row[4],
            }
            for row in rows
        ]
