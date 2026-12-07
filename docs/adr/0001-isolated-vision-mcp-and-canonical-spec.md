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
