from __future__ import annotations

from pathlib import Path
import sys

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings


def main() -> None:
    settings = load_settings()
    schema_path = Path(__file__).resolve().parents[1] / "sql" / "schema.sql"
    schema_sql = schema_path.read_text(encoding="utf-8")
    schema_sql = schema_sql.replace("__EMBEDDING_DIM__", str(settings.embedding_dim))

    with psycopg.connect(settings.db_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)
        conn.commit()

    print("Database initialized.")


if __name__ == "__main__":
    main()
