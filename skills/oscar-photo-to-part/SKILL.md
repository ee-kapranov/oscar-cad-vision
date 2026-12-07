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
