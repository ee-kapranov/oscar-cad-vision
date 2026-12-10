"""Camera metadata extraction and known-lens profile lookup helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from oscar_vision.schemas import CameraMetadata

_EXIF_MAKE = 271
_EXIF_MODEL = 272
_EXIF_ORIENTATION = 274
_EXIF_FOCAL_LENGTH = 37386
_EXIF_LENS_MAKE = 42035
_EXIF_LENS_MODEL = 42036
_EXIF_FOCAL_LENGTH_35MM = 41989


def extract_camera_metadata(source_path: str | Path) -> CameraMetadata | None:
    """Extract non-sensitive camera and lens identifiers from standard EXIF tags."""
    try:
        with Image.open(source_path) as image:
            exif = image.getexif()
    except (OSError, ValueError):
        return None
    if not exif:
        return None

    make = _clean_text(exif.get(_EXIF_MAKE))
    model = _clean_text(exif.get(_EXIF_MODEL))
    lens_make = _clean_text(exif.get(_EXIF_LENS_MAKE))
    lens_model = _clean_text(exif.get(_EXIF_LENS_MODEL))
    focal_length = _positive_float(exif.get(_EXIF_FOCAL_LENGTH))
    focal_length_35mm = _positive_float(exif.get(_EXIF_FOCAL_LENGTH_35MM))
    orientation = exif.get(_EXIF_ORIENTATION)

    metadata = CameraMetadata(
        make=make,
        model=model,
        lens_make=lens_make,
        lens_model=lens_model,
        focal_length_mm=focal_length,
        focal_length_35mm_mm=focal_length_35mm,
        exif_orientation=(
            int(orientation)
            if isinstance(orientation, int) and 1 <= orientation <= 8
            else None
        ),
        source="exif",
    )
    if not any(
        (
            metadata.make,
            metadata.model,
            metadata.lens_make,
            metadata.lens_model,
            metadata.focal_length_mm,
            metadata.focal_length_35mm_mm,
            metadata.exif_orientation,
        )
    ):
        return None
    return metadata


def merge_camera_metadata(
    exif_metadata: CameraMetadata | None,
    user_metadata: CameraMetadata | None,
) -> CameraMetadata | None:
    """Merge explicit user metadata over EXIF while preserving strict schema fields."""
    if exif_metadata is None:
        return user_metadata.model_copy(deep=True) if user_metadata is not None else None
    if user_metadata is None:
        return exif_metadata

    merged: dict[str, Any] = exif_metadata.model_dump(exclude_none=True)
    for key, value in user_metadata.model_dump(exclude_none=True).items():
        if key != "source":
            merged[key] = value
    merged["source"] = "exif_and_user"
    return CameraMetadata.model_validate(merged)


def camera_profile_key(metadata: CameraMetadata) -> str:
    """Build a stable, human-readable lookup key for persisted distortion profiles."""
    return "|".join(
        str(value)
        for value in (
            metadata.make,
            metadata.model,
            metadata.lens_make,
            metadata.lens_model,
            metadata.focal_length_mm,
            metadata.focal_length_35mm_mm,
        )
        if value is not None
    )


def _clean_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _positive_float(value: object) -> float | None:
    if isinstance(value, (tuple, list)) and len(value) == 2:
        denominator = float(value[1])
        if denominator != 0:
            result = float(value[0]) / denominator
            return result if result > 0 else None
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        denominator = float(value.denominator)
        if denominator != 0:
            result = float(value.numerator) / denominator
            return result if result > 0 else None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None
