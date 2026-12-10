#!/usr/bin/env bash
set -euo pipefail

TARGET_DIR="${1:-oscar-cad-vision}"

echo "Scaffolding O.S.C.A.R. repository in: $TARGET_DIR"
mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR"

# 1. Directory tree
mkdir -p \
  docs/adr \
  scripts \
  skills/oscar-photo-to-part \
  oscar_vision/store \
  oscar_vision/calibration \
  oscar_vision/extraction \
  oscar_vision/vision \
  oscar_vision/diff \
  tests/fixtures \
  tests/unit \
  tests/e2e

# 2. .gitignore
cat << 'EOF' > .gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
.eggs/
dist/
build/
.venv/
venv/

# Tooling
.pytest_cache/
.ruff_cache/
.mypy_cache/
.coverage
htmlcov/

# O.S.C.A.R. runtime cache & generated outputs
.oscar_cache/
*.tmp
*.bak

# OS / IDE
.DS_Store
Thumbs.db
.vscode/
.idea/
EOF

# 3. pyproject.toml
cat << 'EOF' > pyproject.toml
[build-system]
requires = ["hatchling>=1.25.0"]
build-backend = "hatchling.build"

[project]
name = "oscar-cad-vision"
version = "0.2.0"
description = "O.S.C.A.R. — Optical System for Calibration, Analysis & Reverse-engineering (MCP server for photo-to-CAD workflows)"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "mcp>=1.2.0",
    "pydantic>=2.7.0",
    "opencv-contrib-python-headless>=4.10.0",
    "numpy>=1.26.0",
    "scipy>=1.13.0",
    "Pillow>=10.3.0",
    "shapely>=2.0.4",
    "reportlab>=4.2.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2.0",
    "ruff>=0.6.0",
]

[project.scripts]
oscar-mcp = "oscar_vision.__main__:main"

[tool.hatch.build.targets.wheel]
packages = ["oscar_vision"]

[tool.ruff]
target-version = "py311"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
EOF

# 4. README.md
cat << 'EOF' > README.md
# O.S.C.A.R. (`oscar-cad-vision`)

**O.S.C.A.R.** (*Optical System for Calibration, Analysis & Reverse-engineering*) is an isolated local MCP server (`oscar-mcp`) that converts calibrated photographs of physical parts into millimeter-accurate parametric specifications (`CanonicalPartSpec`) and closes the visual verification loop with **W.A.L.T.E.R.** (`walter-cad-assistant`).

## Architecture Overview

- **Isolated CV Stack:** Runs in its own Python 3.11+ environment (`OpenCV`, `NumPy`, `SciPy`, `Shapely`, `Pillow`, `ReportLab`) with zero dependencies inside FreeCAD.
- **Metrology-First:** Generates 1:1 printable ArUco calibration mats (`oscar_mat_a4.pdf` / `oscar_mat_a3.pdf`), rectifies perspective, tracks reprojection error, and outputs right-handed Cartesian millimeter coordinates (`Y` up).
- **CV + VLM Split:** OpenCV handles sub-pixel contours, arcs, holes, and slots; VLM inspects hi-res millimeter-gridded ROI crops for engineering semantics (through-hole vs. countersink, fillets, chamfers).
- **Closed Visual Diff:** Compares orthogonal wireframe renders from W.A.L.T.E.R. against rectified part photos with IoU and millimeter contour-error metrics.

## Quick Start

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    ./scripts/verify_local.sh

## Documentation

- `AGENTS.md` — Repository rules and workflow invariants for AI coding agents.
- `docs/PLAN.md` — Sprint-by-sprint engineering plan, contracts, corner cases, and acceptance criteria.
- `docs/adr/` — Append-only Architecture Decision Records.
- `skills/oscar-photo-to-part/SKILL.md` — Reverse-engineering agent workflow skill.
EOF

# 5. AGENTS.md + symlinks
cat << 'EOF' > AGENTS.md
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
EOF

ln -sf AGENTS.md CLAUDE.md
ln -sf AGENTS.md GEMINI.md

# 6. docs/adr/README.md
cat << 'EOF' > docs/adr/README.md
# Architecture Decision Records (ADRs)

ADRs in this directory are **append-only**.
- Use sequential 4-digit numbering: `0001-short-kebab-title.md`.
- Once an ADR is `Accepted`, do not rewrite its decision body. To change direction, create a new ADR that supersedes the previous one.

## Index
- [ADR-0001: Isolated Vision MCP and Canonical Part Spec](0001-isolated-vision-mcp-and-canonical-spec.md)
EOF

# 7. docs/adr/0001-isolated-vision-mcp-and-canonical-spec.md
cat << 'EOF' > docs/adr/0001-isolated-vision-mcp-and-canonical-spec.md
# ADR-0001: Isolated Vision MCP and Canonical Part Specification

* **Status:** Accepted
* **Date:** 2026-12-07
* **Deciders:** Engineer / O.S.C.A.R.
* **Supersedes:** None
* **Affected Modules:** `oscar_vision`, `skills/oscar-photo-to-part`

## Context
Reverse-engineering physical parts from photographs requires computer vision libraries (`OpenCV`, `SciPy`, `Shapely`, `ReportLab`) for ArUco calibration, homography rectification, contour/arc fitting, and visual diffing. Embedding these dependencies inside FreeCAD's bundled Python environment (`walter_bridge`) risks binary/ABI conflicts across AppImage updates, bloats the CAD bridge, and ties optical metrology exclusively to FreeCAD.

## Decision
1. **Standalone MCP Server (`oscar-mcp`):** Implement optical calibration, feature extraction, ROI cropping, and CAD-vs-photo diffing in an independent repository (`oscar-cad-vision`) with its own Python 3.11+ virtual environment.
2. **CAD-Agnostic Canonical Contract:** Expose extracted geometry via a strict versioned `CanonicalPartSpec` (right-handed Cartesian `mm`, `raw_mm` + `snapped_mm` + `confidence`, stable feature IDs `E*`, `H*`, `S*`).
3. **Asset-by-Reference Cache:** Persist raw images, rectified planes, and human caliper overrides (`part_context.json`) in a local session store; exchange `asset_id`, file paths, and compact PNG overlays/crops over MCP.
4. **Minimal W.A.L.T.E.R. Coupling:** W.A.L.T.E.R. requires at most one native bridge addition (`attach_reference_image` via `Image::ImagePlane`) and reuses its existing `capture_viewport` wireframe output to feed `oscar-mcp:compare_cad_to_photo`.

## Alternatives Considered
* **Embed OpenCV in `walter_bridge`:** Rejected due to FreeCAD AppImage Python ABI fragility, GUI-thread risk, and loss of reusability for EDA/LibrePCB or other CAD tools.
* **Pure VLM without CV Metrology:** Rejected because multimodal LLMs cannot reliably measure sub-millimeter dimensions or undo perspective distortion from uncalibrated photos.

## Consequences
* **Positive:** Clean dependency boundary; reusable across FreeCAD (W.A.L.T.E.R.), LibrePCB, and future CAM/EDA connectors; deterministic offline unit/E2E testing via synthetic ground-truth fixtures.
* **Negative / Trade-offs:** Requires running two MCP servers (`oscar-mcp` and `walter-mcp`) and passing file paths between them on the same local machine.
* **Mitigations:** Standardize canonical file paths and coordinate conventions (`mm`, `Y` up) in `schemas.py` and `skills/oscar-photo-to-part/SKILL.md`.
EOF

# 8. docs/PLAN.md
cat << 'EOF' > docs/PLAN.md
# Engineering Plan: O.S.C.A.R. (`oscar-cad-vision`)

## 1. Objective & Scope
Build **O.S.C.A.R.** (*Optical System for Calibration, Analysis & Reverse-engineering*), an isolated local MCP server (`oscar-mcp`) that converts photographs of physical mechanical parts into millimeter-accurate parametric specifications (`CanonicalPartSpec`) and verifies 3D CAD models generated by **W.A.L.T.E.R.** (`walter-cad-assistant`) via closed-loop visual diffing.

### Core MCP Toolset (7 Tools)
1. `generate_calibration_mat` — Generates 1:1 printable PDF mats (`oscar_mat_a4.pdf` / `oscar_mat_a3.pdf`) with 4 ArUco markers (`DICT_4X4_50`, IDs 0-3) and a 100.0 mm printer-scale verification bar.
2. `ingest_photo_set` — Registers 1-3 views (`top`, `side`, `iso`), applies EXIF orientation, checks sharpness, stores assets by reference, and returns compact previews.
3. `calibrate_plane` — Performs perspective rectification (`auto_aruco`, `a4_corners`, or `two_points`), computes `px_per_mm`, reprojection error, optional parallax correction, and renders a millimeter-gridded preview.
4. `extract_part_features` — Segments the part, fits outer contour primitives (`line`, `arc`), detects circular holes and capsule slots, identifies symmetry axes, applies engineering `standard_snap`, and renders a numbered overlay (`E1..En`, `H1..Hk`, `S1..Sm`).
5. `inspect_feature_crop` — Extracts a high-resolution crop from the uncompressed rectified image around a `feature_id` or `bbox_mm` with a fine local millimeter grid for VLM semantic inspection.
6. `update_part_context` — Persists engineer caliper measurements, thickness `Z`, and hole semantics into `part_context.json`, recomputing `CanonicalPartSpec` without re-running CV.
7. `compare_cad_to_photo` — Aligns an orthogonal CAD wireframe render from W.A.L.T.E.R. onto the rectified photo, computes IoU and millimeter contour errors, and returns a color-coded diff overlay.

---

## 2. Sprint Breakdown & Acceptance Criteria

### Sprint 0: Repository Scaffold, Strict Schemas & Session Store
- **Deliverables:**
  - `oscar_vision/schemas.py`: `StrictModel` (`extra="forbid"`), `CalibrationResult`, `CanonicalPartSpec`, `VisualDiffResult`, `PartContext`, `ErrorPayload`.
  - `oscar_vision/errors.py`: structured error codes (`BLURRY_IMAGE`, `MARKERS_NOT_FOUND`, `HIGH_REPROJECTION_ERROR`, `CONTOUR_EXTRACTION_AMBIGUOUS`, `ASSET_NOT_FOUND`, `INVALID_GEOMETRY_INPUT`).
  - `oscar_vision/store/session.py` & `cache_gc.py`: session lifecycle, SHA-256 asset indexing, atomic `part_context.json` persistence (`tmp + os.replace`), TTL cleanup.
  - `oscar_vision/server.py` & `__main__.py`: FastMCP stdio server exposing all 7 tools with strict schemas.
- **Acceptance Criteria:**
  - `oscar-mcp` lists all 7 tools with strict JSON schemas (`additionalProperties: false`).
  - Unknown top-level or nested arguments fail schema validation before tool execution.
  - `SessionStore` reloads persisted `session_id` and `part_context.json` cleanly across process restarts.

### Sprint 1: Calibration Mat, Photo Ingest & Plane Metrology
- **Deliverables:**
  - `oscar_vision/calibration/aruco_mat.py`: vector ReportLab PDF generator for A4/A3 mats with exact millimeter coordinates, 4 corner ArUco markers, and 100.0 mm check scale.
  - `oscar_vision/calibration/detector.py`: ArUco corner detection + `cornerSubPix`, A4 sheet corner fallback, and 2-point ruler fallback.
  - `oscar_vision/calibration/rectify.py`: homography rectification, pixel-to-Cartesian-mm conversion (`Y` up), reprojection error calculation, parallax scale adjustment (`s_top = s_plane * (1 - h / D)`), and millimeter grid overlay.
  - `ingest_photo_set` with EXIF normalization and resolution-normalized Laplacian sharpness gate.
- **Acceptance Criteria:**
  - Synthetic tilted photo (up to 25 deg perspective tilt) rectifies with `reprojection_error_mm <= 0.15`.
  - Missing marker (only 2 or 3 visible) returns `MARKERS_NOT_FOUND` with detected IDs and fallback hint.
  - Exported rectified PNG satisfies `abs(width_px / px_per_mm - plane_size_mm.width) < 1 px`.
  - `part_height_mm > 10` without `camera_distance_mm` emits `PARALLAX_WARNING`.

### Sprint 2: Feature Extraction & Standard Snap
- **Deliverables:**
  - `oscar_vision/extraction/segment.py`: ArUco border masking, `dark_on_light`/`light_on_dark`/`auto` segmentation, HSV shadow suppression.
  - `oscar_vision/extraction/contour_fit.py`: outer contour decomposition into `line` and `arc` (Taubin/Kasa circle fit) with `fit_error_max_mm` and +/-1.5 deg orthogonal classification.
  - `oscar_vision/extraction/holes.py`: inner contour (`RETR_CCOMP`) classification into circular holes (`circularity >= 0.88`) and slots (`length_mm`, `width_mm`, `angle_deg`), plus symmetry axis scoring.
  - `oscar_vision/extraction/standard_snap.py`: `metric_fdm`, `metric_cnc`, and `none` profiles; draft `suggested_varset` and `open_questions_for_engineer`.
  - `oscar_vision/vision/overlay.py`: numbered PNG overlay (`E1`, `H1`, `S1`, symmetry axes).
- **Acceptance Criteria:**
  - On synthetic ground-truth bracket (`60x40 mm`, `R5` fillets, 4x `4.2 mm` holes, 1x `15x5 mm` slot): max dimension error `<= 0.25 mm`, 100% hole/slot recall, valid `suggested_varset`.
  - Low-contrast or ambiguous background returns `CONTOUR_EXTRACTION_AMBIGUOUS` with diagnostic mask PNG.

### Sprint 3: Active ROI Zoom, Engineer Context & Visual Diff
- **Deliverables:**
  - `oscar_vision/vision/cropper.py`: uncompressed hi-res ROI cropping by `feature_id` or `bbox_mm` with configurable `padding_mm` and `grid_step_mm`.
  - `update_part_context`: applies caliper overrides, updates hole semantics, resolves answered questions, persists atomically.
  - `oscar_vision/diff/cad_compare.py`: contour extraction from W.A.L.T.E.R. wireframe PNG, 2D alignment (translation + small rotation), IoU, mean/max contour error (distance transform / Hausdorff), worst-deviation point localization, and green/red diff overlay PNG.
- **Acceptance Criteria:**
  - Identical CAD wireframe vs. synthetic photo yields `iou >= 0.98`, `max_contour_error_mm <= 0.30`, `passed = True`.
  - A `2.0 mm` hole shift or `1.5 mm` wall error yields `passed = False` and localizes `worst_deviation_point_mm` within `1.0 mm` of the injected defect.

### Sprint 4: W.A.L.T.E.R. Integration & Skill Finalization
- **Deliverables:**
  - Companion spec/PR for `walter-cad-assistant`: add native `attach_reference_image(image_path, plane, width_mm, height_mm, origin_offset_mm, transparency, expected_revision)` backed by FreeCAD `Image::ImagePlane` inside atomic transaction + undo.
  - Complete `skills/oscar-photo-to-part/SKILL.md` governing the full reverse-engineering loop.
  - End-to-end test in `tests/e2e/test_photo_to_diff_pipeline.py`.
- **Acceptance Criteria:**
  - Full offline E2E pipeline passes from synthetic tilted photo -> `CanonicalPartSpec` -> simulated CAD wireframe -> `compare_cad_to_photo` (`passed = True`).

---

## 3. Corner Cases Matrix
- **Thick parts (`> 10 mm`):** Parallax enlarges top face; emit `PARALLAX_WARNING`, apply height correction when `part_height_mm` and `camera_distance_mm` are known, prompt caliper confirmation.
- **Light part on white mat:** Support `light_on_dark` polarity and dark center inset option on `oscar_mat_a4.pdf`.
- **Harsh desk-lamp shadows:** Use HSV value/saturation separation; warn on asymmetric edge gradients.
- **Printer scaling drift (e.g., 96% "Fit to Page"):** Support `printer_scale_factor` measured from the printed 100.0 mm verification bar.
- **Through-hole vs. blind pocket / countersink:** Default `semantic_type = "unknown"` and enforce `inspect_feature_crop` or engineer confirmation.
- **Occluded ArUco marker:** Return `MARKERS_NOT_FOUND` listing detected IDs instead of silently guessing homography.

## 4. Verification Strategy
Run `./scripts/verify_local.sh` before every commit:
1. `ruff check oscar_vision tests`
2. `pytest` (unit + synthetic ground-truth + E2E)
3. ADR index and append-only sanity check
EOF

# 9. Skill skeleton
cat << 'EOF' > skills/oscar-photo-to-part/SKILL.md
---
name: oscar-photo-to-part
description: Reverse-engineer a physical mechanical part from calibrated photos using O.S.C.A.R. (oscar-mcp) and build/verify a parametric FreeCAD model in W.A.L.T.E.R. (walter-mcp).
---

# O.S.C.A.R. Photo-to-Part Workflow

1. **Ingest:** Call `ingest_photo_set` with available views (`top`, `side`, `iso`). Reject blurry inputs and ask for a sharper retake if `BLURRY_IMAGE` is returned.
2. **Calibrate:** Call `calibrate_plane` (`auto_aruco` preferred). Do not proceed to blind modeling if `reprojection_error_mm > 0.5`.
3. **Extract:** Call `extract_part_features` with the target manufacturing profile (`metric_fdm` or `metric_cnc`).
4. **Active Zoom (ROI):** Call `inspect_feature_crop` on every hole/slot/chamfer marked `semantic_type: "unknown"` or low `confidence`.
5. **Confirm with Engineer:** Present a concise list of `open_questions_for_engineer` (thickness Z if no side view, fastener/insert types, critical caliper dimensions) and persist answers via `update_part_context`.
6. **Build in W.A.L.T.E.R.:** Attach the rectified image (`attach_reference_image`), create `VarSet`, build fully constrained (`DoF = 0`) native FreeCAD sketches and features.
7. **Verify Visual Diff:** Capture orthogonal `wireframe` view from W.A.L.T.E.R. and run `compare_cad_to_photo`. Fix any deviation exceeding `threshold_mm` before handoff.
EOF

# 10. Python package skeleton
cat << 'EOF' > oscar_vision/__init__.py
"""O.S.C.A.R. — Optical System for Calibration, Analysis & Reverse-engineering."""

__version__ = "0.2.0"
EOF

cat << 'EOF' > oscar_vision/__main__.py
"""CLI / stdio entry point for oscar-mcp."""

from oscar_vision.server import run_server


def main() -> None:
    run_server()


if __name__ == "__main__":
    main()
EOF

cat << 'EOF' > oscar_vision/errors.py
"""Structured error codes and exceptions for O.S.C.A.R."""

from enum import StrEnum
from typing import Any


class OscarErrorCode(StrEnum):
    BLURRY_IMAGE = "BLURRY_IMAGE"
    MARKERS_NOT_FOUND = "MARKERS_NOT_FOUND"
    HIGH_REPROJECTION_ERROR = "HIGH_REPROJECTION_ERROR"
    CONTOUR_EXTRACTION_AMBIGUOUS = "CONTOUR_EXTRACTION_AMBIGUOUS"
    ASSET_NOT_FOUND = "ASSET_NOT_FOUND"
    INVALID_GEOMETRY_INPUT = "INVALID_GEOMETRY_INPUT"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"


class OscarError(Exception):
    """Domain error carrying a machine-readable code and remediation hint."""

    def __init__(
        self,
        code: OscarErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code.value,
            "message": self.message,
            "details": self.details,
            "hint": self.hint,
        }
EOF

cat << 'EOF' > oscar_vision/schemas.py
"""Strict Pydantic v2 data contracts for O.S.C.A.R. MCP tools."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base schema forbidding unknown fields to prevent contract drift."""

    model_config = ConfigDict(extra="forbid")


class PlaneSizeMM(StrictModel):
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)


class BBoxMM(StrictModel):
    x_min: float
    y_min: float
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)


class CalibrationResult(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    session_id: str
    source_asset_id: str
    calibrated_asset_id: str
    calibrated_image_path: str
    method: Literal["auto_aruco", "a4_corners", "two_points"]
    px_per_mm: float = Field(..., gt=0)
    plane_size_mm: PlaneSizeMM
    origin_mode: str = "part_bbox_bottom_left"
    reprojection_error_mm: float = Field(..., ge=0)
    estimated_scale_uncertainty_mm: float = Field(..., ge=0)
    homography_3x3: list[list[float]]
    warnings: list[str] = Field(default_factory=list)


class VisualDiffResult(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    calibrated_asset_id: str
    cad_render_path: str
    alignment_method: str = "contour_icp_2d"
    iou: float = Field(..., ge=0.0, le=1.0)
    mean_contour_error_mm: float = Field(..., ge=0.0)
    max_contour_error_mm: float = Field(..., ge=0.0)
    worst_deviation_point_mm: tuple[float, float]
    passed: bool
    threshold_mm: float = Field(..., gt=0.0)
    overlay_asset_id: str
EOF

cat << 'EOF' > oscar_vision/server.py
"""FastMCP server entry point for O.S.C.A.R. (to be expanded in Sprint 0-3)."""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("oscar-cad-vision")


def run_server() -> None:
    mcp.run(transport="stdio")
EOF

for subpkg in store calibration extraction vision diff; do
  echo "\"\"\"O.S.C.A.R. ${subpkg} subpackage.\"\"\"" > "oscar_vision/${subpkg}/__init__.py"
done

touch tests/__init__.py tests/unit/__init__.py tests/e2e/__init__.py tests/fixtures/__init__.py

# 11. Starter smoke test
cat << 'EOF' > tests/unit/test_scaffold.py
import pytest
from pydantic import ValidationError

from oscar_vision import __version__
from oscar_vision.errors import OscarError, OscarErrorCode
from oscar_vision.schemas import PlaneSizeMM


def test_version_defined() -> None:
    assert __version__ == "0.2.0"


def test_strict_model_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PlaneSizeMM(width=100.0, height=50.0, unexpected=1)  # type: ignore[call-arg]


def test_error_serialization() -> None:
    err = OscarError(
        code=OscarErrorCode.MARKERS_NOT_FOUND,
        message="Only 3 of 4 ArUco markers detected.",
        details={"detected_ids": [0, 1, 2]},
        hint="Retake photo with all 4 corners visible or use two_points fallback.",
    )
    payload = err.to_dict()
    assert payload["error_code"] == "MARKERS_NOT_FOUND"
    assert payload["details"]["detected_ids"] == [0, 1, 2]
EOF

# 12. Local verification script
cat << 'EOF' > scripts/verify_local.sh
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
EOF
chmod +x scripts/verify_local.sh

echo ""
echo "Scaffold complete. Created files:"
find . -maxdepth 3 -not -path './.git*' -not -path './.venv*' | sort
echo ""
echo "Next steps:"
echo "  cd $TARGET_DIR"
echo "  python3 -m venv .venv && source .venv/bin/activate"
echo "  pip install -e '.[dev]'"
echo "  ./scripts/verify_local.sh"