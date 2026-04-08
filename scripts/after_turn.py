from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def _run(script: Path, args: list[str], stdin_payload: str | None = None) -> dict[str, object]:
    completed = subprocess.run(
        [sys.executable, str(script), *args],
        input=stdin_payload,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit_code={completed.returncode}"
        raise RuntimeError(f"{script.name} failed: {detail}")
    return {
        "script": script.name,
        "stdout": completed.stdout.strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run post-turn memory ingestion, feedback, and optional pruning")
    parser.add_argument("--scope", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--session-key", required=True)
    parser.add_argument("--prune", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    payload = sys.stdin.read()
    scripts_dir = Path(__file__).resolve().parent

    steps: list[dict[str, object]] = []
    steps.append(
        _run(
            scripts_dir / "ingest_batch.py",
            ["--scope", args.scope, "--session-id", args.session_id, "--session-key", args.session_key],
            stdin_payload=payload,
        )
    )
    steps.append(
        _run(
            scripts_dir / "reinforce_feedback.py",
            ["--scope", args.scope, "--session-key", args.session_key],
            stdin_payload=payload,
        )
    )
    if args.prune:
        steps.append(_run(scripts_dir / "prune.py", ["--scope", args.scope, "--json"]))

    if args.json:
        print(json.dumps({"status": "ok", "steps": steps}, ensure_ascii=True))
        return

    for step in steps:
        stdout = str(step["stdout"])
        if stdout:
            print(stdout)


if __name__ == "__main__":
    main()
