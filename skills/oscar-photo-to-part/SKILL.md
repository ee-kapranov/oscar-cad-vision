---
name: oscar-photo-to-part
description: Reverse-engineer a physical mechanical part from calibrated photos using O.S.C.A.R. (oscar-mcp) and build/verify a parametric FreeCAD model in W.A.L.T.E.R. (walter-mcp).
---

# O.S.C.A.R. Photo-to-Part Workflow

Use this workflow only when both `oscar-mcp` and `walter-mcp` are available locally.
Do not import or execute FreeCAD inside O.S.C.A.R. Exchange strict JSON, asset IDs,
and local image paths between the two MCP servers.

## Non-negotiable rules

- Keep external geometry in right-handed Cartesian millimeters: `x` right, `y` up,
  angles in degrees counter-clockwise.
- Never replace a measured `raw_mm` value. Engineer caliper values update
  `snapped_mm` through `update_part_context` and take precedence.
- Treat every tool return union as `Success | ErrorPayload`. Stop on an error and
  follow its `hint`; do not fabricate a result or continue with stale assets.
- Use `asset_id` plus the returned local path for every subsequent call. Do not
  embed full-resolution images in JSON.
- The workflow is incomplete until `compare_cad_to_photo` returns `passed = true`.

## Exact O.S.C.A.R. tool calls

### 1. `ingest_photo_set`

Input:

```json
{
  "request": {
    "photos": [{"view": "top", "path": "/absolute/source/photo.png"}],
    "session_id": "optional-existing-session"
  }
}
```

`photos` contains 1-3 unique `top`, `side`, or `iso` views. Save the returned
`session_id`, each `photos[].asset.asset_id`, preview path, dimensions, and
sharpness score.

Recovery:

- `BLURRY_IMAGE`: retake with camera support, even lighting, and no motion blur.
- `ASSET_NOT_FOUND`: correct the absolute local path.
- Other `INVALID_GEOMETRY_INPUT`: decode failure or invalid request; retain the
  original photo and correct the input rather than resizing or converting it
  outside O.S.C.A.R.

### 2. `calibrate_plane`

Input for the preferred mat workflow:

```json
{
  "request": {
    "session_id": "session-id",
    "source_asset_id": "ingested-photo-asset-id",
    "method": "auto_aruco",
    "plane_size_mm": {"width": 210.0, "height": 297.0},
    "printer_scale_factor": 1.0,
    "part_height_mm": null,
    "camera_distance_mm": null
  }
}
```

Allowed `method` values are `auto_aruco`, `a4_corners`, `two_points`, and
`four_points`. Use `four_points` for a cutting mat or square grid with known
plane dimensions. Use `two_points` for a ruler, caliper, scale bar, or another
known-scale segment.
For `two_points`, omit `plane_size_mm` only if the actual measured plane extent is
unknown and provide:

```json
"two_point_reference": {
  "point_a_px": [x1, y1],
  "point_b_px": [x2, y2],
  "distance_mm": measured_distance
}
```

Set `scale_source` inside the reference to `ruler`, `caliper`, `scale_bar`, or
`other_known_scale`. For a known cutting mat or grid, provide ordered corners:

```json
"plane_size_mm": {"width": 300.0, "height": 300.0},
"four_point_reference": {
  "top_left_px": [x1, y1],
  "top_right_px": [x2, y2],
  "bottom_right_px": [x3, y3],
  "bottom_left_px": [x4, y4],
  "scale_source": "cutting_mat"
}
```

Camera make/model/lens/focal EXIF is retained during ingest and may be augmented
by explicit `camera_metadata`. Named `DistortionProfile` records can be registered
and reused, but EXIF focal length alone does not provide absolute millimeters.

For a part taller than 10 mm, provide `part_height_mm` and
`camera_distance_mm` when known. A missing distance produces `PARALLAX_WARNING`.
Save `calibrated_asset_id`, `calibrated_image_path`, `px_per_mm`,
`reprojection_error_mm`, and the homography.

Recovery:

- `MARKERS_NOT_FOUND`: inspect `details.detected_ids`, reveal the missing mat
  markers, retake the image, then retry `auto_aruco`. Use `a4_corners` only when
  the sheet corners are visible and reliable. Do not infer missing markers.
- `HIGH_REPROJECTION_ERROR`: retake with sharper markers, less glare, and a
  flatter mat. If the error remains, use a documented fallback only with the
  engineer's approval.
- Stop before feature extraction if `reprojection_error_mm > 0.15`.
- If `PARALLAX_WARNING` appears, obtain a caliper thickness and camera distance
  before claiming scale accuracy.

### 3. `extract_part_features`

Input:

```json
{
  "request": {
    "session_id": "session-id",
    "calibrated_asset_id": "calibrated-asset-id",
    "standard_snap": "metric_cnc",
    "part_polarity": "auto"
  }
}
```

`standard_snap` is `metric_fdm`, `metric_cnc`, or `none`; `part_polarity` is
`auto`, `dark_on_light`, or `light_on_dark`. Preserve the returned
`spec.outline`, `holes`, `slots`, `symmetry_axes`, suggested VarSet values, raw
measurements, and open questions.

Recovery:

- `CONTOUR_EXTRACTION_AMBIGUOUS`: inspect the diagnostic mask, improve contrast
  or illumination, and retry with an explicit `dark_on_light` or `light_on_dark`.
- `ASSET_NOT_FOUND`: use the calibrated asset from the same `session_id`.
- Never silently accept a missing feature: compare hole/slot counts with the
  source photo and inspect uncertain regions in the next step.

### 4. `inspect_feature_crop`

Call once for every hole or slot with `semantic_type = "unknown"`, every feature
with low confidence, and every ambiguous chamfer/countersink.

By stable feature:

```json
{
  "request": {
    "session_id": "session-id",
    "calibrated_asset_id": "calibrated-asset-id",
    "feature_id": "H1",
    "padding_mm": 2.0,
    "grid_step_mm": 1.0
  }
}
```

Alternatively provide exactly one custom region:

```json
{
  "request": {
    "session_id": "session-id",
    "calibrated_asset_id": "calibrated-asset-id",
    "bbox_mm": {"x_min": 10.0, "y_min": 20.0, "width": 8.0, "height": 8.0},
    "padding_mm": 2.0,
    "grid_step_mm": 0.5
  }
}
```

Use exactly one of `feature_id` and `bbox_mm`. Inspect the returned full-resolution
crop; do not infer hidden depth or hole semantics from a top view alone.

### 5. `update_part_context`

Persist only engineer-confirmed additions and overrides:

```json
{
  "request": {
    "session_id": "session-id",
    "overrides": [
      {
        "override_id": "caliper-h1-diameter",
        "target_feature_id": "H1",
        "property_path": "diameter_mm",
        "value": 4.25,
        "unit": "mm",
        "source": "engineer_caliper"
      }
    ],
    "thickness_z_mm": 3.0,
    "hole_semantics": [
      {
        "feature_id": "H1",
        "semantic_type": "through",
        "depth_mm": null,
        "note": "Confirmed through hole"
      }
    ],
    "answered_questions": [
      {"question_id": "Q_H1_semantics", "answer": "through"}
    ]
  }
}
```

Supported override `source` values are `engineer_caliper`, `engineer_note`, and
`confirmed_semantics`. The returned `spec` is the authoritative model input.
If the engineer has not answered a depth/semantics question, retain it as open
and ask for a side view, section, or direct measurement.

### 6. Build and hand off through W.A.L.T.E.R.

Call `attach_reference_image` with the rectified path and exact scale:

```json
{
  "image_path": "/absolute/.../rectified.png",
  "plane": "XY",
  "width_mm": 210.0,
  "height_mm": 297.0,
  "origin_offset_mm": [0.0, 0.0, 0.0],
  "transparency": 60.0,
  "expected_revision": 0
}
```

The implementation must be a native FreeCAD `Image::ImagePlane` transaction.
See `docs/WALTER_INTEGRATION.md` for the companion-side contract. Build a
parametric VarSet and native fully constrained sketches/features. Do not freehand
trace into O.S.C.A.R. or place CAD geometry in an image-processing function.

### 7. Mandatory `compare_cad_to_photo` loop

After modeling, call W.A.L.T.E.R.'s `capture_viewport`:

```json
{
  "display_mode": "wireframe",
  "resolution": [2100, 2970],
  "views": ["top"],
  "output_dir": "/absolute/project/oscar-captures",
  "overwrite": true,
  "frame_object_name": "OscarReferenceImage"
}
```

Use the returned local PNG path as `cad_render_path` in:

```json
{
  "request": {
    "session_id": "session-id",
    "calibrated_asset_id": "calibrated-asset-id",
    "cad_render_path": "/absolute/.../wireframe-top.png",
    "threshold_mm": 0.3,
    "max_rotation_deg": 5.0,
    "max_translation_mm": 10.0
  }
}
```

Repeat until the tool returns `passed = true`:

1. Inspect `worst_deviation_point_mm` and the red/green overlay.
2. Correct the CAD or the confirmed `part_context` measurement at that feature;
   do not merely increase `threshold_mm` to hide a mismatch.
3. Rebuild natively in W.A.L.T.E.R.
4. Capture a fresh orthographic `wireframe` view at the same aspect and scale.
5. Call `compare_cad_to_photo` again and retain the latest overlay and metrics.

The handoff is blocked on `iou < 0.98`, `max_contour_error_mm > threshold_mm`,
`passed = false`, an asset error, or a mismatched projection. Report the final
IoU, mean/max contour errors, threshold, and worst deviation point.

## Optional calibration-mat call

`generate_calibration_mat` is outside the photo-to-diff loop but may create a
printable source mat:

```json
{
  "request": {
    "paper_size": "a4",
    "session_id": "optional-session-id",
    "output_path": null,
    "dark_center_inset": false
  }
}
```

It emits a `DICT_4X4_50` mat with marker IDs 0-3 and a 100.0 mm verification bar.
Verify the printed bar before using `printer_scale_factor = 1.0`; otherwise set
the factor to measured bar length divided by 100.0 mm.
