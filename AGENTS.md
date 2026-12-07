# AGENTS.md — O.S.C.A.R. (`oscar-cad-vision`)

## Mission
Build and maintain **O.S.C.A.R.** (`oscar-mcp`), an isolated local MCP server for optical calibration, 2D feature extraction, active ROI inspection, and CAD-vs-photo visual diffing designed to pair with **W.A.L.T.E.R.** (`walter-cad-assistant`).

## Non-Negotiable Invariants
1. **Environment Isolation:** Never import FreeCAD modules (`FreeCAD`, `FreeCADGui`, `Part`, `Sketcher`) inside `oscar-cad-vision`. Keep CV and CAD strictly decoupled via canonical JSON and image paths.
2. **Coordinate System:** All external geometric outputs MUST be in right-handed Cartesian millimeters (`mm`, `Y` up, angles in `deg` CCW) matching FreeCAD Sketcher. Pixel-to-mm conversion (`Y` flip) occurs strictly inside `oscar_vision/calibration/rectify.py`.
3. **Raw + Snapped Preservation:** Never overwrite raw CV measurements. Every extracted dimension must preserve `raw_mm`, `snapped_mm`, and `confidence`. Human caliper overrides live in `part_context.json` (`overrides`) and always take precedence over CV guesses.
4. **Strict Contracts:** All Pydantic v2 models in `oscar_vision/schemas.py` must inherit from `StrictModel` (`ConfigDict(extra="forbid")`). No untyped `dict` payloads at MCP tool boundaries.
5. **Asset-by-Reference:** Store full-resolution images in `.oscar_cache/<session_id>/` (or configured cache dir). Pass `asset_id` and file paths between tools; return compact PNG previews/crops as MCP `Image` content.
6. **Atomic Persistence:** Write `part_context.json` and cache metadata atomically (`temp file + os.replace`).
7. **Append-Only ADRs:** Never modify or delete accepted ADR files in `docs/adr/` except updating their `Status` header when superseded by a newer ADR.
8. **Local Verification Only:** No GitHub Actions or cloud CI assumptions. Every milestone must pass `./scripts/verify_local.sh` locally (`ruff`, `pytest`, ADR check).

## Working Protocol
- Before making changes, read `docs/PLAN.md`, `docs/adr/README.md`, and inspect `git status` / `git log -n 5 --oneline`.
- Implement one sprint or task slice at a time with synthetic ground-truth tests (`tests/fixtures/`).
- Do not fabricate accuracy claims: measure actual reprojection error, contour fit error, and diff error on synthetic fixtures.
