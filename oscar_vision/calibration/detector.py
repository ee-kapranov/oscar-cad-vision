"""Calibration-plane feature detection with explicit metrology fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from oscar_vision.calibration.aruco_mat import (
    MARKER_IDS,
    PaperSize,
    marker_corner_points_mm,
)
from oscar_vision.errors import OscarError, OscarErrorCode

CalibrationMethod = Literal[
    "auto_aruco",
    "a4_corners",
    "two_points",
    "four_points",
]


@dataclass(frozen=True)
class PlaneDetection:
    """Matched image and physical-plane coordinates."""

    source_points_px: np.ndarray
    target_points_mm: np.ndarray
    detected_marker_ids: tuple[int, ...] = ()


def detect_calibration_points(
    image: np.ndarray,
    *,
    method: CalibrationMethod,
    paper_size: PaperSize,
    printer_scale_factor: float,
) -> PlaneDetection:
    """Detect point correspondences for a selected calibration method."""
    if method == "auto_aruco":
        return _detect_aruco(image, paper_size, printer_scale_factor)
    if method == "a4_corners":
        return _detect_sheet_corners(image, printer_scale_factor)
    raise ValueError("two_points calibration does not detect plane correspondences")


def _detect_aruco(
    image: np.ndarray, paper_size: PaperSize, printer_scale_factor: float
) -> PlaneDetection:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    marker_corners, marker_ids_raw, _ = detector.detectMarkers(gray)

    marker_ids: list[int] = []
    detected: dict[int, np.ndarray] = {}
    if marker_ids_raw is not None:
        marker_pairs = zip(
            marker_ids_raw.reshape(-1),
            marker_corners,
            strict=True,
        )
        for marker_id_value, corners in marker_pairs:
            marker_id = int(marker_id_value)
            marker_ids.append(marker_id)
            points = corners.reshape(4, 2).astype(np.float32)
            refined = cv2.cornerSubPix(
                gray,
                points,
                winSize=(5, 5),
                zeroZone=(-1, -1),
                criteria=(
                    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                    30,
                    0.01,
                ),
            )
            if marker_id in MARKER_IDS and marker_id not in detected:
                detected[marker_id] = refined

    missing_ids = sorted(set(MARKER_IDS) - set(detected))
    if missing_ids:
        details: dict[str, list[int]] = {
            "detected_ids": sorted(set(marker_ids)),
            "missing_ids": missing_ids,
            "required_ids": list(MARKER_IDS),
        }
        raise OscarError(
            OscarErrorCode.MARKERS_NOT_FOUND,
            f"Only {len(detected)} of 4 ArUco markers were detected.",
            details=details,
            hint=(
                "Retake the photo with all four corner markers visible, "
                "or use a4_corners/two_points."
            ),
        )

    target = marker_corner_points_mm(paper_size, printer_scale_factor)
    source_points = np.concatenate([detected[marker_id] for marker_id in MARKER_IDS])
    target_points = np.concatenate([target[marker_id] for marker_id in MARKER_IDS])
    return PlaneDetection(
        source_points_px=source_points.astype(np.float32),
        target_points_mm=target_points.astype(np.float32),
        detected_marker_ids=tuple(sorted(detected)),
    )


def _detect_sheet_corners(image: np.ndarray, printer_scale_factor: float) -> PlaneDetection:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 10, 40)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(image.shape[0] * image.shape[1])
    candidates: list[np.ndarray] = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, closed=True)
        approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, closed=True)
        if len(approximation) != 4:
            continue
        if cv2.contourArea(approximation) >= image_area * 0.2:
            candidates.append(approximation.reshape(4, 2).astype(np.float32))

    if not candidates:
        raise OscarError(
            OscarErrorCode.MARKERS_NOT_FOUND,
            "The A4/A3 sheet perimeter could not be detected.",
            details={"detected_ids": [], "fallback": "two_points"},
            hint="Increase contrast around the paper edge or use two_points calibration.",
        )

    corners = max(candidates, key=lambda candidate: cv2.contourArea(candidate))
    source = _order_quad(corners)
    source = cv2.cornerSubPix(
        gray,
        source,
        winSize=(5, 5),
        zeroZone=(-1, -1),
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.01,
        ),
    )
    width_mm, height_mm = 210.0 * printer_scale_factor, 297.0 * printer_scale_factor
    target = np.array(
        [[0.0, 0.0], [width_mm, 0.0], [width_mm, height_mm], [0.0, height_mm]],
        dtype=np.float32,
    )
    return PlaneDetection(source_points_px=source, target_points_mm=target)


def _order_quad(points: np.ndarray) -> np.ndarray:
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    top_left_index = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    return np.roll(ordered, -top_left_index, axis=0)
