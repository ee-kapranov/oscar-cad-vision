# O.S.C.A.R. (`oscar-cad-vision`)

**O.S.C.A.R.** (_Optical System for Calibration, Analysis & Reverse-engineering_) is an isolated local MCP server (`oscar-mcp`) that converts calibrated photographs of physical parts into millimeter-accurate parametric specifications (`CanonicalPartSpec`) and closes the visual verification loop with **W.A.L.T.E.R.** (`walter-cad-assistant`).

## Architecture Overview

- **Isolated CV Stack:** Runs in its own Python 3.11+ environment (`OpenCV`, `NumPy`, `SciPy`, `Shapely`, `Pillow`, `ReportLab`) with zero dependencies inside FreeCAD.
- **Metrology-First:** Generates 1:1 printable ArUco calibration mats (`oscar_mat_a4.pdf` / `oscar_mat_a3.pdf`), rectifies perspective, tracks reprojection error, and outputs right-handed Cartesian millimeter coordinates (`Y` up).
- **Generic Scale Sources:** Supports ArUco, sheet corners, two-point rulers/calipers/scale bars, and four-point cutting mats or square grids.
- **Camera Reuse:** Extracts standard camera/lens/focal EXIF metadata and stores named lens distortion profiles for later sessions.
- **CV + VLM Split:** OpenCV handles sub-pixel contours, arcs, holes, and slots; VLM inspects hi-res millimeter-gridded ROI crops for engineering semantics (through-hole vs. countersink, fillets, chamfers).
- **Closed Visual Diff:** Compares orthogonal wireframe renders from W.A.L.T.E.R. against rectified part photos with IoU and millimeter contour-error metrics.

## Quick Start

```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    ./scripts/verify_local.sh
```

## Documentation

- `AGENTS.md` — Repository rules and workflow invariants for AI coding agents.
- `docs/PLAN.md` — Sprint-by-sprint engineering plan, contracts, corner cases, and acceptance criteria.
- `docs/WALTER_INTEGRATION.md` — Exact `Image::ImagePlane` attachment and wireframe handoff contract.
- `docs/adr/` — Append-only Architecture Decision Records.
- `skills/oscar-photo-to-part/SKILL.md` — Reverse-engineering agent workflow skill.
