# ADR-0003: Uncalibrated Sketch and Model Render Analysis

* **Status:** Accepted
* **Date:** 2026-12-29
* **Deciders:** Engineer / O.S.C.A.R. / W.A.L.T.E.R.
* **Supersedes:** None
* **Affected Modules:** `oscar_vision/extraction/sketch.py`, `oscar_vision/diff/render_compare.py`, `oscar_vision/schemas.py`, `oscar_vision/server.py`, `scripts/verify_local.sh`

## Context
Previously, O.S.C.A.R. required physical calibration (`calibrate_plane` with ArUco markers, sheet corners, four-point plane, or two-point scale) before feature extraction and supported CAD comparison only against a calibrated photograph (`compare_cad_to_photo`). That left two high-volume image workflows unserved by O.S.C.A.R.:

1. **Uncalibrated user sketches and dimension photos** (hand sketches, screenshots, annotated photos without a calibration mat), which previously forced full-resolution images into the LLM chat context.
2. **Model viewport render analysis** (empty-viewport checks, foreground coverage, and before/after render diffs), which previously sent full viewport PNGs into LLM vision contexts repeatedly.

## Decision
1. Add `analyze_sketch_image` to accept an uncalibrated local image (`image_path` or `asset_id`), normalize orientation, extract relative outline/hole topology, and isolate compact `dimension_crops` (ROI crops around candidate annotation/label clusters) inside `.oscar_cache/<session_id>/`.
2. Add `analyze_model_renders` to inspect one or more model render PNGs (`render_paths`) and optional `baseline_paths`, returning structural coverage metrics, blank-frame detection, pixel-diff summaries, bounding boxes of changed regions, and compact diff crops stored in `.oscar_cache/<session_id>/`.
3. Keep `include_crops: bool = False` as the default on both tools so callers receive compact JSON metrics and local crop paths with **zero** inline image tokens unless cropped regions are explicitly requested.
4. Preserve all existing invariants: no FreeCAD imports, `StrictModel` schemas, and asset-by-reference storage.

## Consequences
* **Positive:** Every user image (sketch, dimension photo, calibrated photo) and model render check can route through O.S.C.A.R., dramatically reducing full-image vision tokens and repeated inspection turns.
* **Trade-offs:** Without a physical scale reference, `analyze_sketch_image` outputs normalized `[0, 1]` geometry and relies on compact ROI crops for reading human-written numeric annotations.
