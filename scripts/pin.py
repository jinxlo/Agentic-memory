from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings
from src.db import MemoryDB


def main() -> None:
    parser = argparse.ArgumentParser(description="Pin or unpin a chunk or memory")
    parser.add_argument("--kind", required=True, choices=["chunk", "memory"])
    parser.add_argument("--id", required=True, type=int)
    parser.add_argument("--value", choices=["true", "false"], default="true")
    args = parser.parse_args()

    settings = load_settings()
    db = MemoryDB(settings.db_dsn)
    pinned = args.value == "true"

    with db.connect() as conn:
        db.set_pinned(conn, args.kind, args.id, pinned)
        conn.commit()

    print(f"Updated {args.kind} id={args.id} pinned={pinned}")


if __name__ == "__main__":
    main()
