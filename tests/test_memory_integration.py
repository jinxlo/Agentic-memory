from __future__ import annotations

import json
import subprocess
import sys
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings
from src.db import MemoryDB
from src.embeddings import EmbeddingClient
from src.retrieval import rerank_chunks, rerank_memories


class MemoryIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = load_settings()
        cls.db = MemoryDB(cls.settings.db_dsn)
        cls.embedder = EmbeddingClient(
            cls.settings.embedding_provider,
            cls.settings.fastembed_model,
            cls.settings.ollama_base_url,
            cls.settings.ollama_embed_model,
        )
        subprocess.run([sys.executable, "scripts/init_db.py"], cwd=ROOT, check=True)

    def test_after_turn_pipeline_updates_event_and_ingests_messages(self) -> None:
        scope = f"test-after-turn:{uuid.uuid4().hex}"
        session_id = f"sess-{uuid.uuid4().hex[:8]}"
        session_key = f"agent:test:{uuid.uuid4().hex[:8]}"

        with self.db.connect() as conn:
            memory_id = self.db.upsert_memory(
                conn,
                memory_scope=scope,
                kind="preference",
                content="Luis prefers Friday deployments.",
                embedding=self.embedder.embed("Luis prefers Friday deployments."),
                importance=0.85,
                metadata={"seed": True},
            )
            conn.commit()

        context = subprocess.run(
            [
                sys.executable,
                "scripts/context_for_agent.py",
                "--scope",
                scope,
                "--query",
                "what deployment day does Luis prefer",
                "--include-memories",
                "--json",
                "--record-event",
                "--session-id",
                session_id,
                "--session-key",
                session_key,
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        context_payload = json.loads(context.stdout)
        self.assertIsNotNone(context_payload["event_id"])

        payload = {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Luis prefers Friday deployments."}]},
                {"role": "assistant", "content": [{"type": "text", "text": "We should deploy on Friday."}]},
            ]
        }
        result = subprocess.run(
            [
                sys.executable,
                "scripts/after_turn.py",
                "--scope",
                scope,
                "--session-id",
                session_id,
                "--session-key",
                session_key,
                "--json",
            ],
            cwd=ROOT,
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        result_payload = json.loads(result.stdout)
        self.assertEqual(result_payload["status"], "ok")

        with self.db.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT was_helpful, evaluated_at FROM retrieval_events WHERE id = %s", (context_payload["event_id"],))
                was_helpful, evaluated_at = cur.fetchone()
                cur.execute("SELECT COUNT(*) FROM documents WHERE memory_scope = %s AND source = %s", (scope, "session_message"))
                document_count = cur.fetchone()[0]
                cur.execute("SELECT access_count FROM memories WHERE id = %s", (memory_id,))
                access_count = cur.fetchone()[0]

        self.assertTrue(was_helpful)
        self.assertIsNotNone(evaluated_at)
        self.assertGreaterEqual(document_count, 2)
        self.assertGreaterEqual(access_count, 1)

    def test_dedupe_pinning_and_prune_work_together(self) -> None:
        scope = f"test-memory:{uuid.uuid4().hex}"
        dim = self.settings.embedding_dim
        vec_pref = [1.0] + [0.0] * (dim - 1)
        vec_dec = [0.0, 1.0] + [0.0] * (dim - 2)
        vec_misc = [0.0, 0.0, 1.0] + [0.0] * (dim - 3)

        with self.db.connect() as conn:
            pref_doc = self.db.upsert_document(conn, scope, "session_message", "pref-doc", {"role": "user"})
            stale_doc = self.db.upsert_document(conn, scope, "session_message", "stale-doc", {"role": "assistant"})

            inserted_pref, skipped_pref = self.db.replace_document_chunks(
                conn,
                scope,
                pref_doc,
                [("Luis prefers Friday deployments.", 0, vec_pref, {"role": "user"}, 0.85, False)],
                duplicate_threshold=0.92,
            )
            inserted_dup, skipped_dup = self.db.replace_document_chunks(
                conn,
                scope,
                stale_doc,
                [("Luis prefers Friday deployments.", 0, vec_pref, {"role": "user"}, 0.1, False)],
                duplicate_threshold=0.92,
            )
            self.assertEqual(inserted_pref, 1)
            self.assertEqual(skipped_pref, 0)
            self.assertEqual(inserted_dup, 0)
            self.assertEqual(skipped_dup, 1)

            preference_id = self.db.upsert_memory(
                conn,
                scope,
                "preference",
                "Luis prefers Friday deployments.",
                vec_pref,
                0.85,
                {"kind": "preference"},
            )
            decision_id = self.db.upsert_memory(
                conn,
                scope,
                "decision",
                "We decided to use provider beta for this release.",
                vec_dec,
                0.9,
                {"kind": "decision"},
            )
            self.db.set_pinned(conn, "memory", decision_id, True)

            pinned_memories = rerank_memories(self.db.retrieve_memories(conn, scope, vec_misc, 1), 1)
            self.assertTrue(any(row["id"] == decision_id and row["pinned"] for row in pinned_memories))

            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE chunks
                    SET importance = 0.1,
                        access_count = 0,
                        pinned = FALSE,
                        created_at = NOW() - INTERVAL '10 days'
                    WHERE document_id = %s
                    RETURNING id
                    """,
                    (pref_doc,),
                )
                stale_chunk_id = cur.fetchone()[0]

            archived = self.db.archive_stale_chunks(conn, older_than_days=7, importance_threshold=0.2, limit=50, memory_scope=scope)
            self.assertGreaterEqual(archived, 1)

            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM archived_chunks WHERE original_chunk_id = %s", (stale_chunk_id,))
                archived_count = cur.fetchone()[0]

            conn.commit()

        self.assertEqual(archived_count, 1)


if __name__ == "__main__":
    unittest.main()
