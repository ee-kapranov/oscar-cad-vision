#!/usr/bin/env bash
set -euo pipefail

echo "[1/3] Checking ADR structure..."
test -f docs/adr/README.md
test -f docs/adr/0001-isolated-vision-mcp-and-canonical-spec.md

echo "[2/3] Running ruff..."
ruff check oscar_vision tests

echo "[3/3] Running pytest..."
pytest

echo "All O.S.C.A.R. local checks passed."
