from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings
from src.db import MemoryDB


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive stale low-value chunks")
    parser.add_argument("--scope", help="Optional memory scope filter")
    parser.add_argument("--older-than-days", type=int, help="Minimum age in days")
    parser.add_argument("--importance-threshold", type=float, help="Maximum chunk importance to archive")
    parser.add_argument("--max-rows", type=int, default=500)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    db = MemoryDB(settings.db_dsn)

    with db.connect() as conn:
        archived = db.archive_stale_chunks(
            conn,
            older_than_days=args.older_than_days or settings.prune_age_days,
            importance_threshold=args.importance_threshold if args.importance_threshold is not None else settings.prune_importance_threshold,
            limit=args.max_rows,
            memory_scope=args.scope,
        )
        conn.commit()

    payload = {"archived_chunks": archived, "scope": args.scope}
    if args.json:
        print(json.dumps(payload, ensure_ascii=True))
        return
    print(f"Archived chunks: {archived}")


if __name__ == "__main__":
    main()
