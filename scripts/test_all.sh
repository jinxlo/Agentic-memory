#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"

python3 "$repo_root/scripts/init_db.py"
python3 -m unittest discover -s "$repo_root/tests" -v
npm --prefix "$repo_root/plugin" test
