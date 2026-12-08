"""Render numbered feature overlays on calibrated photographs."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from oscar_vision.schemas import CanonicalPartSpec, PointMM

_EDGE_COLOR = (255, 80, 40)
_HOLE_COLOR = (40, 210, 255)
_SLOT_COLOR = (255, 110, 210)
_AXIS_COLOR = (80, 255, 80)


def render_feature_overlay(
    image: NDArray[np.uint8],
    spec: CanonicalPartSpec,
    *,
    px_per_mm: float,
) -> NDArray[np.uint8]:
    """Draw outline IDs, holes, slots, and symmetry axes with Y-up conversion."""
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    height_px = overlay.shape[0]
    for feature in spec.outline:
        start = _to_pixel(feature.start_mm, height_px, px_per_mm)
        end = _to_pixel(feature.end_mm, height_px, px_per_mm)
        if feature.type == "line":
            cv2.line(overlay, start, end, _EDGE_COLOR, 2, cv2.LINE_AA)
            label = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
        else:
            center = _to_pixel(feature.center_mm, height_px, px_per_mm)
            radius_px = round(feature.raw_mm * px_per_mm)
            cv2.ellipse(
                overlay,
                center,
                (radius_px, radius_px),
                0.0,
                -feature.end_angle_deg,
                -feature.start_angle_deg,
                _EDGE_COLOR,
                2,
                cv2.LINE_AA,
            )
            label = start
        _label(overlay, label, feature.feature_id, _EDGE_COLOR)

    for hole in spec.holes:
        center = _to_pixel(hole.center_mm, height_px, px_per_mm)
        radius = max(1, round((hole.snapped_mm or hole.raw_mm) * px_per_mm / 2.0))
        cv2.circle(overlay, center, radius, _HOLE_COLOR, 2, cv2.LINE_AA)
        _label(overlay, (center[0], center[1] - radius - 3), hole.feature_id, _HOLE_COLOR)

    for slot in spec.slots:
        center = _to_pixel(slot.center_mm, height_px, px_per_mm)
        length = (slot.length.snapped_mm or slot.length.raw_mm) * px_per_mm
        width = (slot.width.snapped_mm or slot.width.raw_mm) * px_per_mm
        cv2.ellipse(
            overlay,
            center,
            (max(1, round(length / 2.0)), max(1, round(width / 2.0))),
            -slot.angle_deg,
            0.0,
            360.0,
            _SLOT_COLOR,
            2,
            cv2.LINE_AA,
        )
        _label(
            overlay,
            (center[0], center[1] - round(width / 2.0) - 3),
            slot.feature_id,
            _SLOT_COLOR,
        )

    for index, axis in enumerate(spec.symmetry_axes, start=1):
        start = _to_pixel(axis.start_mm, height_px, px_per_mm)
        end = _to_pixel(axis.end_mm, height_px, px_per_mm)
        cv2.line(overlay, start, end, _AXIS_COLOR, 1, cv2.LINE_AA)
        _label(overlay, (start[0] + 3, start[1] - 3), f"A{index}", _AXIS_COLOR)
    return overlay


def _to_pixel(point: PointMM, image_height_px: int, px_per_mm: float) -> tuple[int, int]:
    return (
        round(point.x * px_per_mm),
        round(image_height_px - 1 - point.y * px_per_mm),
    )


def _label(
    image: NDArray[np.uint8],
    origin: tuple[int, int],
    text: str,
    color: tuple[int, int, int],
) -> None:
    x = min(max(2, origin[0]), image.shape[1] - 20)
    y = min(max(18, origin[1]), image.shape[0] - 2)
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )
