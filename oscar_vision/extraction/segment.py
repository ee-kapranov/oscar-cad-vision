"""Segmentation of a calibrated part photograph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from oscar_vision.errors import OscarError, OscarErrorCode

PartPolarity = Literal["dark_on_light", "light_on_dark", "auto"]
_AMBIENT_CONTRAST_MIN = 12.0
_MIN_COMPONENT_AREA_FRACTION = 0.0002
_MAX_COMPONENT_AREA_FRACTION = 0.45


class AmbiguousSegmentationError(OscarError):
    """Segmentation failure carrying a human-readable diagnostic PNG source."""

    def __init__(
        self,
        message: str,
        *,
        diagnostic_mask: NDArray[np.uint8],
        details: dict[str, float | int | str],
    ) -> None:
        super().__init__(
            OscarErrorCode.CONTOUR_EXTRACTION_AMBIGUOUS,
            message,
            details=details,
            hint="Improve contrast and even illumination, then retry with an explicit polarity.",
        )
        self.diagnostic_mask = diagnostic_mask


@dataclass(frozen=True)
class SegmentationResult:
    """A single connected foreground with its child contours preserved."""

    mask: NDArray[np.uint8]
    outer_contour: NDArray[np.int32]
    polarity: Literal["dark_on_light", "light_on_dark"]
    contrast: float
    coverage_fraction: float


def segment_part(
    image: NDArray[np.uint8],
    *,
    polarity: PartPolarity = "auto",
) -> SegmentationResult:
    """Isolate one part while masking ArUco borders and colored cast shadows."""
    if image.ndim not in (2, 3):
        raise OscarError(
            OscarErrorCode.INVALID_GEOMETRY_INPUT,
            "Segmentation expects a grayscale or color image.",
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    excluded = _aruco_border_mask(gray)
    polarities: tuple[Literal["dark_on_light", "light_on_dark"], ...] = (
        ("dark_on_light", "light_on_dark") if polarity == "auto" else (polarity,)
    )

    candidates = [
        _segment_candidate(image, gray, excluded, candidate_polarity)
        for candidate_polarity in polarities
    ]
    result = max(
        candidates,
        key=lambda candidate: (candidate.contrast, candidate.coverage_fraction),
    )
    if (
        result.contrast < _AMBIENT_CONTRAST_MIN
        or result.coverage_fraction < _MIN_COMPONENT_AREA_FRACTION
        or result.coverage_fraction > _MAX_COMPONENT_AREA_FRACTION
    ):
        diagnostic = _render_diagnostic_mask(gray, result.mask, excluded)
        raise AmbiguousSegmentationError(
            "No unique high-contrast part contour could be isolated.",
            diagnostic_mask=diagnostic,
            details={
                "requested_polarity": polarity,
                "selected_polarity": result.polarity,
                "contrast": round(result.contrast, 3),
                "coverage_fraction": round(result.coverage_fraction, 6),
                "minimum_contrast": _AMBIENT_CONTRAST_MIN,
            },
        )
    return result


def _segment_candidate(
    image: NDArray[np.uint8],
    gray: NDArray[np.uint8],
    excluded: NDArray[np.uint8],
    polarity: Literal["dark_on_light", "light_on_dark"],
) -> SegmentationResult:
    valid_pixels = gray[excluded == 0]
    if valid_pixels.size < 16:
        empty = np.zeros_like(gray)
        return SegmentationResult(empty, np.empty((0, 1, 2), np.int32), polarity, 0.0, 0.0)

    threshold, _ = cv2.threshold(valid_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold_value = int(threshold)
    if polarity == "dark_on_light":
        candidate = np.where(gray < threshold_value, 255, 0).astype(np.uint8)
    else:
        candidate = np.where(gray > threshold_value, 255, 0).astype(np.uint8)
    candidate[excluded != 0] = 0
    candidate = _suppress_cast_shadows(candidate, image)
    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    if component_count <= 1:
        empty = np.zeros_like(gray)
        return SegmentationResult(empty, np.empty((0, 1, 2), np.int32), polarity, 0.0, 0.0)

    image_area = float(gray.size)
    selectable: list[int] = []
    for label in range(1, component_count):
        x, y, width, height, area = (int(value) for value in stats[label])
        touches_frame = (
            x <= 1
            or y <= 1
            or x + width >= gray.shape[1] - 1
            or y + height >= gray.shape[0] - 1
        )
        if not touches_frame and area / image_area >= _MIN_COMPONENT_AREA_FRACTION:
            selectable.append(label)
    if not selectable:
        selectable = list(range(1, component_count))
    selected_label = max(selectable, key=lambda label: int(stats[label, cv2.CC_STAT_AREA]))

    selected = np.where(labels == selected_label, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return SegmentationResult(selected, np.empty((0, 1, 2), np.int32), polarity, 0.0, 0.0)
    outer = max(contours, key=cv2.contourArea)
    component_mask = np.zeros_like(selected)
    cv2.drawContours(component_mask, [outer], -1, 255, thickness=cv2.FILLED)
    selected = cv2.bitwise_and(selected, component_mask)
    contrast = _component_contrast(gray, selected, component_mask)
    coverage = float(cv2.countNonZero(selected)) / image_area
    return SegmentationResult(selected, outer, polarity, contrast, coverage)


def _aruco_border_mask(gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
    excluded = np.zeros_like(gray)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, _, _ = detector.detectMarkers(gray)
    if corners:
        padding = max(2, round(min(gray.shape) * 0.004))
        for corner_set in corners:
            points = corner_set[0].astype(np.int32)
            x_min = max(0, int(points[:, 0].min()) - padding)
            x_max = min(gray.shape[1], int(points[:, 0].max()) + padding + 1)
            y_min = max(0, int(points[:, 1].min()) - padding)
            y_max = min(gray.shape[0], int(points[:, 1].max()) + padding + 1)
            excluded[y_min:y_max, x_min:x_max] = 255
    return excluded


def _suppress_cast_shadows(
    candidate: NDArray[np.uint8],
    image: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    if image.ndim != 3:
        return candidate
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    colored_shadow = (candidate != 0) & (saturation > 35) & (value < 210)
    if float(np.count_nonzero(colored_shadow)) < 0.08 * float(np.count_nonzero(candidate)):
        candidate = candidate.copy()
        candidate[colored_shadow] = 0
    return candidate


def _component_contrast(
    gray: NDArray[np.uint8],
    selected: NDArray[np.uint8],
    filled: NDArray[np.uint8],
) -> float:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    neighborhood = cv2.dilate(filled, kernel)
    background = (neighborhood != 0) & (filled == 0)
    inside = selected != 0
    if not np.any(background) or not np.any(inside):
        return 0.0
    return abs(float(np.median(gray[inside])) - float(np.median(gray[background])))


def _render_diagnostic_mask(
    gray: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    excluded: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    diagnostic = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    diagnostic[mask != 0] = (30, 180, 30)
    diagnostic[excluded != 0] = (30, 30, 210)
    return diagnostic
