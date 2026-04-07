from __future__ import annotations

from contextlib import contextmanager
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
        document_id: int,
        chunks: Sequence[Tuple[str, int, List[float], Dict[str, Any]]],
    ) -> None:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            cur.executemany(
                """
                INSERT INTO chunks(document_id, content, chunk_index, embedding, metadata)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (document_id, content, idx, _vector_literal(embedding), _json(metadata))
                    for content, idx, embedding, metadata in chunks
                ],
            )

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
                   c.embedding <=> %s::vector AS distance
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
            rows = cur.fetchall()

        out: List[Dict[str, Any]] = []
        for row in rows:
            out.append(
                {
                    "id": row[0],
                    "content": row[1],
                    "metadata": row[2],
                    "source": row[3],
                    "title": row[4],
                    "distance": float(row[5]),
                }
            )
        return out

    def add_memory(
        self,
        conn: psycopg.Connection,
        memory_scope: str,
        kind: str,
        content: str,
        embedding: List[float],
        importance: float,
        metadata: Dict[str, Any],
    ) -> int:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memories(memory_scope, kind, content, embedding, importance, metadata)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (memory_scope, kind, content, _vector_literal(embedding), importance, _json(metadata)),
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
                       embedding <=> %s::vector AS distance
                FROM memories
                WHERE memory_scope = %s
                ORDER BY (embedding <=> %s::vector) ASC, importance DESC
                LIMIT %s
                """,
                (_vector_literal(query_embedding), memory_scope, _vector_literal(query_embedding), top_k),
            )
            rows = cur.fetchall()

        out: List[Dict[str, Any]] = []
        for row in rows:
            out.append(
                {
                    "id": row[0],
                    "kind": row[1],
                    "content": row[2],
                    "importance": float(row[3]),
                    "metadata": row[4],
                    "distance": float(row[5]),
                }
            )
        return out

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
