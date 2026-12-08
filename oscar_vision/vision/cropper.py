"""Render full-resolution feature inspection crops in Cartesian millimeters."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin

import cv2
import numpy as np
from numpy.typing import NDArray

from oscar_vision.schemas import BBoxMM, CanonicalPartSpec, PointMM


@dataclass(frozen=True)
class FeatureCrop:
    """One annotated crop and its clamped Cartesian bounds."""

    image: NDArray[np.uint8]
    bbox_mm: BBoxMM


def render_feature_crop(
    image: NDArray[np.uint8],
    spec: CanonicalPartSpec,
    *,
    px_per_mm: float,
    feature_id: str | None = None,
    bbox_mm: BBoxMM | None = None,
    padding_mm: float = 2.0,
    grid_step_mm: float = 1.0,
) -> FeatureCrop:
    """Crop by feature or Cartesian bbox and add a local millimeter grid."""
    if (feature_id is None) == (bbox_mm is None):
        raise ValueError("provide exactly one of feature_id or bbox_mm")
    if px_per_mm <= 0.0 or padding_mm < 0.0 or grid_step_mm <= 0.0:
        raise ValueError("crop scale and grid inputs must be positive")

    selected_bbox = bbox_mm or feature_bbox_mm(spec, feature_id or "")
    requested_x_min = selected_bbox.x_min - padding_mm
    requested_y_min = selected_bbox.y_min - padding_mm
    requested_x_max = selected_bbox.x_min + selected_bbox.width + padding_mm
    requested_y_max = selected_bbox.y_min + selected_bbox.height + padding_mm
    height_px, width_px = image.shape[:2]

    x0 = _clamp(round(requested_x_min * px_per_mm), 0, width_px - 1)
    x1 = _clamp(round(requested_x_max * px_per_mm), x0 + 1, width_px)
    y0 = _clamp(round(height_px - requested_y_max * px_per_mm), 0, height_px - 1)
    y1 = _clamp(round(height_px - requested_y_min * px_per_mm), y0 + 1, height_px)

    crop = image[y0:y1, x0:x1].copy()
    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR) if crop.ndim == 2 else crop.copy()
    _draw_local_grid(crop, (x0, y0), image.shape[:2], px_per_mm, grid_step_mm)
    cv2.drawMarker(
        crop,
        (crop.shape[1] // 2, crop.shape[0] // 2),
        (0, 0, 255),
        cv2.MARKER_CROSS,
        markerSize=max(9, round(2.0 * px_per_mm)),
        thickness=1,
        line_type=cv2.LINE_AA,
    )

    actual_bbox = BBoxMM(
        x_min=x0 / px_per_mm,
        y_min=(height_px - y1) / px_per_mm,
        width=(x1 - x0) / px_per_mm,
        height=(y1 - y0) / px_per_mm,
    )
    return FeatureCrop(image=crop, bbox_mm=actual_bbox)


def feature_bbox_mm(spec: CanonicalPartSpec, feature_id: str) -> BBoxMM:
    """Return a Cartesian feature bounding box with schema geometry semantics."""
    points: list[PointMM] = []
    for feature in spec.outline:
        if feature.feature_id != feature_id:
            continue
        points.extend((feature.start_mm, feature.end_mm))
        if feature.type == "arc":
            points.extend(
                (
                    PointMM(
                        x=feature.center_mm.x - feature.raw_mm,
                        y=feature.center_mm.y - feature.raw_mm,
                    ),
                    PointMM(
                        x=feature.center_mm.x + feature.raw_mm,
                        y=feature.center_mm.y + feature.raw_mm,
                    ),
                )
            )
        return _bbox(points)
    for hole in spec.holes:
        if hole.feature_id != feature_id:
            continue
        radius = (hole.snapped_mm if hole.snapped_mm is not None else hole.raw_mm) / 2.0
        return _bbox(
            [
                PointMM(x=hole.center_mm.x - radius, y=hole.center_mm.y - radius),
                PointMM(x=hole.center_mm.x + radius, y=hole.center_mm.y + radius),
            ]
        )
    for slot in spec.slots:
        if slot.feature_id != feature_id:
            continue
        half_length = (
            slot.length.snapped_mm if slot.length.snapped_mm is not None else slot.length.raw_mm
        ) / 2.0
        half_width = (
            slot.width.snapped_mm if slot.width.snapped_mm is not None else slot.width.raw_mm
        ) / 2.0
        angle = radians(slot.angle_deg)
        half_x = abs(half_length * cos(angle)) + abs(half_width * sin(angle))
        half_y = abs(half_length * sin(angle)) + abs(half_width * cos(angle))
        return _bbox(
            [
                PointMM(x=slot.center_mm.x - half_x, y=slot.center_mm.y - half_y),
                PointMM(x=slot.center_mm.x + half_x, y=slot.center_mm.y + half_y),
            ]
        )
    raise ValueError(f"feature_id is not present in the canonical spec: {feature_id}")


def _bbox(points: list[PointMM]) -> BBoxMM:
    x_min = min(point.x for point in points)
    x_max = max(point.x for point in points)
    y_min = min(point.y for point in points)
    y_max = max(point.y for point in points)
    return BBoxMM(
        x_min=x_min,
        y_min=y_min,
        width=max(1e-6, x_max - x_min),
        height=max(1e-6, y_max - y_min),
    )


def _draw_local_grid(
    crop: NDArray[np.uint8],
    origin_px: tuple[int, int],
    full_shape: tuple[int, int],
    px_per_mm: float,
    grid_step_mm: float,
) -> None:
    full_height_px = full_shape[0]
    x0, y0 = origin_px
    height_px, width_px = crop.shape[:2]
    x_start_mm = x0 / px_per_mm
    x_end_mm = (x0 + width_px) / px_per_mm
    y_start_mm = (full_height_px - (y0 + height_px)) / px_per_mm
    y_end_mm = (full_height_px - y0) / px_per_mm

    x_mm = np.ceil(x_start_mm / grid_step_mm) * grid_step_mm
    while x_mm <= x_end_mm:
        x_px = round(x_mm * px_per_mm) - x0
        if 0 <= x_px < width_px:
            cv2.line(crop, (x_px, 0), (x_px, height_px - 1), (170, 170, 170), 1)
        x_mm += grid_step_mm
    y_mm = np.ceil(y_start_mm / grid_step_mm) * grid_step_mm
    while y_mm <= y_end_mm:
        y_px = full_height_px - round(y_mm * px_per_mm) - y0
        if 0 <= y_px < height_px:
            cv2.line(crop, (0, y_px), (width_px - 1, y_px), (170, 170, 170), 1)
        y_mm += grid_step_mm


def _clamp(value: int, lower: int, upper: int) -> int:
    return min(max(value, lower), upper)
