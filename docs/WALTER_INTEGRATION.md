# W.A.L.T.E.R. Integration Contract

This repository defines the O.S.C.A.R. side of the local, asset-by-reference
integration with `walter-cad-assistant`. It does not contain or modify the
FreeCAD bridge. Implement the companion operations in `walter-cad-assistant`;
O.S.C.A.R. must continue to import no FreeCAD modules.

## Shared geometry and transport contract

- All dimensions cross the MCP boundary in millimeters.
- Reference-plane coordinates are right-handed Cartesian with `Y` up. The image
  pixels are top-left-origin; the W.A.L.T.E.R. bridge must map image-local
  `(0, 0)` to the configured `origin_offset_mm` and apply the `Y`-up plane
  orientation when placing the image.
- Paths must be readable absolute local filesystem paths. Both servers run on
  the same host; no base64 image payload is required.
- Read-only calibration and diff products are O.S.C.A.R. cache assets. W.A.L.T.E.R.
  must not mutate them.
- A W.A.L.T.E.R. state revision is required for reference attachment. A stale
  `expected_revision` must fail without changing the document.

## `attach_reference_image`

W.A.L.T.E.R. must expose one strict MCP tool:

```text
attach_reference_image(
    image_path: str,
    plane: Literal["XY", "XZ", "YZ"],
    width_mm: float > 0,
    height_mm: float > 0,
    origin_offset_mm: tuple[float, float, float],
    transparency: float = 50.0,
    expected_revision: int >= 0
)
```

O.S.C.A.R. supplies these values from one successful `calibrate_plane` result:

| Parameter | Source |
| --- | --- |
| `image_path` | `calibrated_image_path` |
| `width_mm` | `plane_size_mm.width` |
| `height_mm` | `plane_size_mm.height` |
| `plane` | Orthographic modeling plane; normally `XY` for a top photo |
| `origin_offset_mm` | Explicit model-plane origin, normally `[0, 0, 0]` |
| `transparency` | Display-only percentage in the closed range 0-100 |
| `expected_revision` | W.A.L.T.E.R.'s current inspected document revision |

The bridge implementation must:

1. Validate the strict input schema before document mutation.
2. Resolve and validate a local readable raster image and decode its dimensions.
3. In one undoable transaction, create a FreeCAD `Image::ImagePlane`, set its
   image path, physical `XSize`/`YSize` from `width_mm`/`height_mm`, place it on
   `plane`, apply `origin_offset_mm`, and set display transparency.
4. Add the plane to the active document without converting it to a Part feature.
5. Recompute the document and verify the object exists and remains reversible.
6. Return the new object name, authoritative revision, applied plane, path, and
   physical dimensions. If any validation or recompute step fails, abort the
   transaction and restore the prior document state.

Example request:

```json
{
  "image_path": "/home/user/.oscar_cache/session/assets/rectified.png",
  "plane": "XY",
  "width_mm": 210.0,
  "height_mm": 297.0,
  "origin_offset_mm": [0.0, 0.0, 0.0],
  "transparency": 60.0,
  "expected_revision": 7
}
```

`attach_reference_image` is display geometry only. Canonical dimensions and
human overrides remain in O.S.C.A.R.'s `CanonicalPartSpec`.

### Failure semantics

- Missing/unreadable/unsupported image: return a structured asset error; mutate
  neither the document nor its revision.
- Invalid width, height, plane, offset, or transparency: return a schema or
  geometry validation error before mutation.
- Stale revision: return the current revision and require a fresh inspection.
- FreeCAD object creation or recompute failure: roll back the complete transaction,
  including the document tree and display properties.

## `capture_viewport` wireframe handoff

Reuse W.A.L.T.E.R.'s existing `capture_viewport` tool. The exact verification
request is:

```json
{
  "display_mode": "wireframe",
  "resolution": [2100, 2970],
  "views": ["top"],
  "output_dir": "/absolute/walter-output-directory",
  "overwrite": true,
  "frame_object_name": "OscarReferenceImage"
}
```

Requirements for the resulting capture:

- Capture an orthographic projection matching the calibrated photo. `top`
  corresponds to the normal `XY` reference plane; do not compare an isometric,
  perspective, or shaded view.
- Render model edges black on a white or near-white background with no grid,
  shadows, selection highlight, axis triad, dimensions, section plane, or
  reference `ImagePlane`.
- Preserve the full calibrated plane aspect ratio. `resolution` should be chosen
  so horizontal and vertical pixels represent the same millimeter scale.
- Keep the camera centered on the same physical frame. O.S.C.A.R. permits only
  bounded translation/rotation alignment; it must not compensate for a changed
  projection or zoom.
- Return a readable local PNG path plus `pixel_scale_mm`. A missing path, non-PNG file, or failed capture
  is an error and must stop the loop.
- Frame the exact attached image plane, not `fitAll()`, and use an orthographic
  camera. Hide the reference `ImagePlane` before saving the wireframe.
- Match the calibrated plane aspect ratio. O.S.C.A.R. rejects a mismatched
  projection before attempting contour alignment.

Pass the returned PNG path to `compare_cad_to_photo`:

```json
{
  "request": {
    "session_id": "oscar-session-id",
    "calibrated_asset_id": "oscar-calibrated-asset-id",
    "cad_render_path": "/absolute/path/from/capture_viewport.png",
    "threshold_mm": 0.3,
    "max_rotation_deg": 5.0,
    "max_translation_mm": 10.0
  }
}
```

The comparison is successful only when `passed` is true, which requires both
`iou >= 0.98` and `max_contour_error_mm <= threshold_mm`. `mean_contour_error_mm`
and `max_contour_error_mm` are the engineering pass metrics. The result includes
both `overlay_asset_id` and its readable absolute `overlay_path`. If it fails, use
`worst_deviation_point_mm` and the diff overlay to correct the native model, then
repeat capture and comparison.
Raising `threshold_mm`, hiding mismatched geometry, or reusing a stale capture is
not an acceptable recovery.

## Revision and session sequence

1. O.S.C.A.R. ingests, calibrates, extracts, inspects, and persists engineer
   context.
2. W.A.L.T.E.R. inspects the active document and records its revision.
3. W.A.L.T.E.R. attaches the rectified image atomically.
4. W.A.L.T.E.R. builds native parametric geometry and records the new revision.
5. W.A.L.T.E.R. captures a clean orthographic wireframe PNG.
6. O.S.C.A.R. compares the capture with the calibrated image.
7. On failure, return to step 4 and regenerate the capture; on success, report the
   measured metrics and final revision.
