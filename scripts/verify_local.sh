#!/usr/bin/env bash
set -euo pipefail

if [[ -x ".venv/bin/python" ]]; then
    PATH="$PWD/.venv/bin:$PATH"
fi

echo "[1/5] Checking ADR structure..."
test -f docs/adr/README.md
test -f docs/adr/0001-isolated-vision-mcp-and-canonical-spec.md
test -f docs/adr/0002-universal-image-scale-and-camera-profiles.md
test -f docs/adr/0003-sketch-and-render-analysis.md

echo "[2/5] Checking FreeCAD import isolation..."
python - <<'PY'
import ast
from pathlib import Path

forbidden = {"FreeCAD", "FreeCADGui", "Part", "Sketcher"}
violations = []
for path in Path("oscar_vision").rglob("*.py"):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = {alias.name.split(".", 1)[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots = {node.module.split(".", 1)[0]}
        else:
            continue
        blocked = sorted(roots & forbidden)
        if blocked:
            violations.append(f"{path}:{node.lineno}: {', '.join(blocked)}")

if violations:
    raise SystemExit("Forbidden FreeCAD imports:\n" + "\n".join(violations))
PY

echo "[3/5] Checking strict registration of all MCP tools..."
python - <<'PY'
from oscar_vision.server import mcp

expected = {
    "generate_calibration_mat",
    "ingest_photo_set",
    "calibrate_plane",
    "extract_part_features",
    "inspect_feature_crop",
    "update_part_context",
    "compare_cad_to_photo",
    "register_distortion_profile",
    "list_distortion_profiles",
    "analyze_sketch_image",
    "analyze_model_renders",
}
tools = {tool.name: tool for tool in mcp._tool_manager.list_tools()}
registered = set(tools)
if registered != expected:
    raise SystemExit(
        f"MCP tool registry mismatch: expected {sorted(expected)}, got {sorted(registered)}"
    )

for name in sorted(expected):
    tool = tools[name]
    if tool.parameters.get("additionalProperties") is not False:
        raise SystemExit(f"{name}: top-level MCP arguments allow unknown properties")
    request = tool.parameters.get("properties", {}).get("request", {})
    reference = request.get("$ref")
    if not reference:
        raise SystemExit(f"{name}: registered request is not a schema reference")
    definition_name = reference.rsplit("/", 1)[-1]
    definition = tool.parameters.get("$defs", {}).get(definition_name, {})
    if definition.get("additionalProperties") is not False:
        raise SystemExit(f"{name}: request schema allows unknown properties")
PY

echo "[4/5] Running ruff..."
ruff check oscar_vision tests

echo "[5/5] Running pytest (skips forbidden)..."
set +e
pytest_output="$(pytest -ra 2>&1)"
pytest_status=$?
set -e
printf '%s\n' "$pytest_output"
if [[ $pytest_status -ne 0 ]]; then
    exit "$pytest_status"
fi
if grep -Eq '(^|[[:space:]])[1-9][0-9]* skipped([,[:space:]]|$)' <<<"$pytest_output"; then
    echo "Pytest reported skipped tests; Sprint verification requires zero skips." >&2
    exit 1
fi

echo "All O.S.C.A.R. local checks passed."
