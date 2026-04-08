from __future__ import annotations

import unittest

from src.enrichment import extract_structured_memories
from src.retrieval import rerank_chunks, rerank_memories


class RetrievalAndEnrichmentTests(unittest.TestCase):
    def test_extract_structured_memories_detects_stable_types(self) -> None:
        text = (
            "We decided to use provider beta for this release. "
            "Luis prefers Friday deployments. "
            "The release code is beta-77."
        )

        extracted = extract_structured_memories(text)

        self.assertEqual(len(extracted), 3)
        self.assertEqual(extracted[0]["kind"], "decision")
        self.assertEqual(extracted[1]["kind"], "preference")
        self.assertEqual(extracted[2]["kind"], "fact")

    def test_rerank_memories_keeps_pinned_items_visible(self) -> None:
        rows = [
            {
                "id": 1,
                "content": "Luis prefers Friday deployments.",
                "distance": 0.9,
                "importance": 0.8,
                "access_count": 0,
                "created_at": "2026-04-08T00:00:00+00:00",
                "pinned": True,
            },
            {
                "id": 2,
                "content": "Provider beta is the current release target.",
                "distance": 0.2,
                "importance": 0.8,
                "access_count": 2,
                "created_at": "2026-04-08T00:00:00+00:00",
                "pinned": False,
            },
        ]

        ranked = rerank_memories(rows, 1)

        self.assertEqual(ranked[0]["id"], 1)
        self.assertTrue(ranked[0]["pinned"])

    def test_rerank_chunks_penalizes_tool_noise(self) -> None:
        rows = [
            {
                "id": 1,
                "content": "Luis prefers Friday deployments.",
                "metadata": {"role": "user"},
                "distance": 0.2,
                "importance": 0.8,
                "access_count": 1,
                "created_at": "2026-04-08T00:00:00+00:00",
                "pinned": False,
            },
            {
                "id": 2,
                "content": "[tool_result] {'status': 'ok'}",
                "metadata": {"role": "tool"},
                "distance": 0.2,
                "importance": 0.8,
                "access_count": 1,
                "created_at": "2026-04-08T00:00:00+00:00",
                "pinned": False,
            },
        ]

        ranked = rerank_chunks("when should we deploy", rows, 2)

        self.assertEqual(ranked[0]["id"], 1)
        self.assertLess(ranked[1]["score"], ranked[0]["score"])


if __name__ == "__main__":
    unittest.main()
