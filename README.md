# O.S.C.A.R. (`oscar-cad-vision`)

**O.S.C.A.R.** (_Optical System for Calibration, Analysis & Reverse-engineering_) is an isolated local MCP server (`oscar-mcp`) for optical calibration, uncalibrated sketch/dimension-photo analysis, model render inspection/diffing, and closed-loop visual verification with [**W.A.L.T.E.R.** (`walter-cad-assistant`)](https://github.com/ee-kapranov/walter-cad-assistant).

## Capabilities (11 Strict MCP Tools)

- **Calibrated Photo-to-CAD:** `generate_calibration_mat`, `ingest_photo_set`, `calibrate_plane` (ArUco, A4/sheet corners, cutting-mat 4-point homography, 2-point ruler/caliper), `extract_part_features`, `inspect_feature_crop`, `update_part_context`, `compare_cad_to_photo`.
- **Camera Profiles:** `register_distortion_profile`, `list_distortion_profiles` (EXIF extraction + persistent lens distortion profiles).
- **Token-Efficient Sketch & Model Render Analysis:**
  - `analyze_sketch_image` — extracts normalized outline/hole topology and compact annotation ROI crops from uncalibrated user sketches or dimension photos (`include_crops=false` by default).
  - `analyze_model_renders` — inspects model viewport PNGs (blank-frame check, foreground coverage, edge density) and compares before/after renders to emit diff metrics and compact change crops (`include_crops=false` by default).
- **Isolated & Strict:** Runs in its own Python 3.11+ environment (`OpenCV`, `NumPy`, `SciPy`, `Shapely`, `Pillow`, `ReportLab`) with zero FreeCAD imports and `StrictModel` (`extra="forbid"`) schemas.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
./scripts/verify_local.sh
```

Or install directly from GitHub:

```bash
pip install "git+https://github.com/ee-kapranov/oscar-cad-vision.git"
```

### Register as an MCP Server

```bash
# Antigravity / Claude Code / Gemini CLI
agy mcp add oscar oscar-mcp
# or inside a cloned repo:
agy mcp add oscar /path/to/oscar-cad-vision/.venv/bin/oscar-mcp
```

## Documentation

- [AGENTS.md](AGENTS.md) — Repository rules and isolation invariants.
- [docs/PLAN.md](docs/PLAN.md) — Engineering plan, contracts, and acceptance criteria.
- [docs/WALTER_INTEGRATION.md](docs/WALTER_INTEGRATION.md) — Companion `Image::ImagePlane` and wireframe handoff contract with W.A.L.T.E.R.
- [docs/adr/](docs/adr/) — Append-only Architecture Decision Records.
- [skills/oscar-photo-to-part/SKILL.md](skills/oscar-photo-to-part/SKILL.md) — Reverse-engineering agent workflow skill.

## License

Licensed under the **W.A.L.T.E.R. Source-Available License 1.0** — see [LICENSE.md](LICENSE.md).
