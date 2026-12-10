# ADR-0002: Universal Image Scale and Camera Profiles

* **Status:** Accepted
* **Date:** 2026-12-10
* **Deciders:** Engineer / O.S.C.A.R.
* **Supersedes:** None
* **Affected Modules:** `oscar_vision/calibration`, `oscar_vision/schemas.py`, `oscar_vision/store`, `skills/oscar-photo-to-part`

## Context
Physical-part measurements cannot depend only on O.S.C.A.R. printed ArUco mats.
Useful photographs may contain a cutting mat with known square pitch, a ruler or
scale bar, a caliper, a plain sheet with known dimensions, or a camera with prior
EXIF and distortion information.

## Decision
1. O.S.C.A.R. accepts calibration references as one of: ArUco markers, sheet
   corners, four known plane corners, or two known image points at a measured
   millimeter distance.
2. A two-point reference may represent a ruler, caliper, scale bar, or another
   known scale. A four-point reference may represent a cutting mat or square grid.
   The source type is retained in calibration metadata.
3. Image ingest extracts make/model/lens/focal EXIF fields and merges explicit
   operator camera metadata without replacing the original asset.
4. Distortion coefficients are stored only as a local, named `DistortionProfile`
   linked by camera/lens metadata and `profile_id`. EXIF focal length alone never
   implies an absolute millimeter scale.
5. Absolute scale always requires a physical reference or calibrated camera
   geometry with a known camera distance. The existing parallax warning and
   reprojection checks remain mandatory.

## Consequences
* **Positive:** ArUco remains preferred but is no longer the only supported
  measurement workflow. Cutting mats, rulers, calipers, and stored lens profiles
  can all contribute metadata or scale.
* **Trade-offs:** Two-point calibration does not correct perspective and can only
  be trusted for locally planar views aligned to the measured segment.
* **Mitigations:** Four-point homography performs plane rectification and reports
  reprojection error; operator overrides and raw CV measurements remain separate.
