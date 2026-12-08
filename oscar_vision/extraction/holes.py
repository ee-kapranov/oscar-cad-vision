"""Classify inner contours and detect part symmetry."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from oscar_vision.calibration.rectify import pixel_to_cartesian_mm
from oscar_vision.schemas import HoleFeature, MeasuredMM, PointMM, SlotFeature, SymmetryAxis

_CIRCULARITY_MIN = 0.88
_SYMMETRY_SCORE_MIN = 0.78


def classify_inner_contours(
    mask: NDArray[np.uint8],
    *,
    image_height_px: int,
    px_per_mm: float,
) -> tuple[list[HoleFeature], list[SlotFeature]]:
    """Find circular holes and capsule-like slots in the selected part mask."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return [], []
    hierarchy = hierarchy[0]
    hole_contours: list[NDArray[np.int32]] = []
    slot_contours: list[NDArray[np.int32]] = []
    minimum_area_px = max(4.0, 1.0 * px_per_mm * px_per_mm)
    inner = [contour for contour, node in zip(contours, hierarchy, strict=True) if node[3] >= 0]
    for contour in sorted(inner, key=lambda value: _contour_center_px(value)[0]):
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        if area < minimum_area_px or perimeter <= 0.0:
            continue
        circularity = _circularity(contour)
        if circularity >= _CIRCULARITY_MIN:
            hole_contours.append(contour)
        elif _looks_like_capsule(contour, px_per_mm):
            slot_contours.append(contour)

    hole_contours.sort(
        key=lambda contour: (
            _contour_center_px(contour)[1],
            _contour_center_px(contour)[0],
        )
    )
    slot_contours.sort(
        key=lambda contour: (
            _contour_center_px(contour)[1],
            _contour_center_px(contour)[0],
        )
    )
    holes = [
        _make_hole(contour, index, image_height_px, px_per_mm)
        for index, contour in enumerate(hole_contours, start=1)
    ]
    slots = [
        _make_slot(contour, index, image_height_px, px_per_mm)
        for index, contour in enumerate(slot_contours, start=1)
    ]
    return holes, slots


def detect_symmetry_axes(
    mask: NDArray[np.uint8],
    *,
    image_height_px: int,
    px_per_mm: float,
) -> list[SymmetryAxis]:
    """Score vertical and horizontal reflections of the selected mask."""
    points = cv2.findNonZero(mask)
    if points is None:
        return []
    x, y, width, height = cv2.boundingRect(points)
    cropped = mask[y : y + height, x : x + width] != 0
    scores = (
        ("vertical", _reflection_iou(cropped, cv2.flip(cropped, 1))),
        ("horizontal", _reflection_iou(cropped, cv2.flip(cropped, 0))),
    )
    axes: list[SymmetryAxis] = []
    x_min, y_min = float(x), float(y)
    x_max, y_max = float(x + width - 1), float(y + height - 1)
    x_mid, y_mid = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    for orientation, score in scores:
        if score < _SYMMETRY_SCORE_MIN:
            continue
        if orientation == "vertical":
            start_px, end_px, angle = (x_mid, y_max), (x_mid, y_min), 90.0
        else:
            start_px, end_px, angle = (x_min, y_mid), (x_max, y_mid), 0.0
        start = pixel_to_cartesian_mm(
            start_px,
            image_height_px=image_height_px,
            px_per_mm=px_per_mm,
        )
        end = pixel_to_cartesian_mm(
            end_px,
            image_height_px=image_height_px,
            px_per_mm=px_per_mm,
        )
        axes.append(
            SymmetryAxis(
                start_mm=PointMM(x=start[0], y=start[1]),
                end_mm=PointMM(x=end[0], y=end[1]),
                angle_deg=angle,
                confidence=score,
            )
        )
    return axes


def _make_hole(
    contour: NDArray[np.int32],
    index: int,
    image_height_px: int,
    px_per_mm: float,
) -> HoleFeature:
    center_px, radius_px = cv2.minEnclosingCircle(contour)
    center = pixel_to_cartesian_mm(
        center_px,
        image_height_px=image_height_px,
        px_per_mm=px_per_mm,
    )
    diameter_mm = max(0.0, (2.0 * float(radius_px) - 1.0) / px_per_mm)
    circularity = _circularity(contour)
    return HoleFeature(
        feature_id=f"H{index}",
        center_mm=PointMM(x=center[0], y=center[1]),
        raw_mm=diameter_mm,
        snapped_mm=diameter_mm,
        confidence=min(1.0, circularity),
    )


def _make_slot(
    contour: NDArray[np.int32],
    index: int,
    image_height_px: int,
    px_per_mm: float,
) -> SlotFeature:
    center_px, size, angle = cv2.minAreaRect(contour)
    width_px, height_px = size
    if width_px >= height_px:
        length_px, short_px, angle_px = width_px, height_px, angle
    else:
        length_px, short_px, angle_px = height_px, width_px, angle + 90.0
    center = pixel_to_cartesian_mm(
        center_px,
        image_height_px=image_height_px,
        px_per_mm=px_per_mm,
    )
    angle_deg = float((-angle_px) % 180.0)
    length_mm = float(max(0.0, length_px - 1.0) / px_per_mm)
    width_mm = float(max(0.0, short_px - 1.0) / px_per_mm)
    confidence = float(np.clip(min(length_mm / max(width_mm, 1e-6), 8.0) / 3.0, 0.0, 1.0))
    return SlotFeature(
        feature_id=f"S{index}",
        center_mm=PointMM(x=center[0], y=center[1]),
        length=MeasuredMM(raw_mm=length_mm, snapped_mm=length_mm, confidence=confidence),
        width=MeasuredMM(raw_mm=width_mm, snapped_mm=width_mm, confidence=confidence),
        angle_deg=angle_deg,
        confidence=confidence,
    )


def _looks_like_capsule(contour: NDArray[np.int32], px_per_mm: float) -> bool:
    _, (width, height), _ = cv2.minAreaRect(contour)
    short = min(width, height)
    long = max(width, height)
    if short < 1.5 * px_per_mm or long / max(short, 1.0) < 1.6:
        return False
    area_ratio = cv2.contourArea(contour) / max(width * height, 1.0)
    return 0.68 <= area_ratio <= 0.96


def _circularity(contour: NDArray[np.int32]) -> float:
    hull = cv2.convexHull(contour)
    area = float(cv2.contourArea(hull))
    perimeter = float(cv2.arcLength(hull, True))
    if perimeter <= 0.0:
        return 0.0
    return float(4.0 * np.pi * area / (perimeter * perimeter))


def _contour_center_px(contour: NDArray[np.int32]) -> tuple[float, float]:
    center, _ = cv2.minEnclosingCircle(contour)
    return float(center[0]), float(center[1])


def _reflection_iou(left: NDArray[np.bool_], right: NDArray[np.bool_]) -> float:
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left & right) / union) if union else 0.0
