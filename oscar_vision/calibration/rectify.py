"""Perspective rectification and Cartesian millimeter conversion."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from oscar_vision.calibration.aruco_mat import PAPER_SIZES_MM, PaperSize
from oscar_vision.calibration.detector import CalibrationMethod, detect_calibration_points
from oscar_vision.errors import OscarError, OscarErrorCode

BASE_OUTPUT_PX_PER_MM = 4.0
MAX_REPROJECTION_ERROR_MM = 0.15
PREVIEW_MAX_DIMENSION_PX = 1024
_MM_GRID_STEP = 1.0
_MAJOR_GRID_STEP_MM = 10.0


@dataclass(frozen=True)
class RectificationResult:
    """Native image and calibration measurements."""

    calibrated_image: np.ndarray
    preview_image: np.ndarray
    homography_3x3: np.ndarray
    px_per_mm: float
    plane_width_mm: float
    plane_height_mm: float
    reprojection_error_mm: float
    scale_uncertainty_mm: float
    warnings: tuple[str, ...]


def rectify_plane(
    image: np.ndarray,
    *,
    method: CalibrationMethod,
    plane_size_mm: tuple[float, float] | None,
    two_point_reference: tuple[tuple[float, float], tuple[float, float], float] | None,
    four_point_reference: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]
    | None = None,
    printer_scale_factor: float = 1.0,
    part_height_mm: float | None = None,
    camera_distance_mm: float | None = None,
) -> RectificationResult:
    """Rectify a photo and produce a millimeter-gridded compact preview."""
    paper_size = _infer_paper_size(plane_size_mm)
    nominal_width_mm, nominal_height_mm = PAPER_SIZES_MM[paper_size]
    if plane_size_mm is None:
        plane_size_mm = (nominal_width_mm, nominal_height_mm)
    else:
        nominal_width_mm, nominal_height_mm = plane_size_mm

    physical_plane_width_mm = nominal_width_mm * printer_scale_factor
    physical_plane_height_mm = nominal_height_mm * printer_scale_factor
    warnings: list[str] = []
    parallax_scale = 1.0
    if part_height_mm is not None and part_height_mm > 10.0:
        if camera_distance_mm is None:
            warnings.append("PARALLAX_WARNING")
        elif part_height_mm >= camera_distance_mm:
            raise OscarError(
                OscarErrorCode.INVALID_GEOMETRY_INPUT,
                "part_height_mm must be smaller than camera_distance_mm.",
                details={
                    "part_height_mm": part_height_mm,
                    "camera_distance_mm": camera_distance_mm,
                },
            )
        else:
            parallax_scale = 1.0 - part_height_mm / camera_distance_mm

    output_px_per_mm = BASE_OUTPUT_PX_PER_MM / parallax_scale
    if method == "two_points":
        if two_point_reference is None:
            raise OscarError(
                OscarErrorCode.INVALID_GEOMETRY_INPUT,
                "two_point_reference is required for two_points calibration.",
            )
        point_a, point_b, distance_mm = two_point_reference
        distance_px = float(np.linalg.norm(np.asarray(point_b) - np.asarray(point_a)))
        output_px_per_mm = (distance_px / distance_mm) / parallax_scale
        calibrated = image.copy()
        plane_width = calibrated.shape[1] / output_px_per_mm
        plane_height = calibrated.shape[0] / output_px_per_mm
        warnings.append("perspective_not_corrected")
        preview = render_grid_preview(
            calibrated,
            px_per_mm=output_px_per_mm,
        )
        return RectificationResult(
            calibrated_image=calibrated,
            preview_image=preview,
            homography_3x3=np.eye(3, dtype=np.float64),
            px_per_mm=output_px_per_mm,
            plane_width_mm=plane_width,
            plane_height_mm=plane_height,
            reprojection_error_mm=0.0,
            scale_uncertainty_mm=printer_scale_factor / output_px_per_mm,
            warnings=tuple(warnings),
        )

    if method == "four_points":
        if four_point_reference is None:
            raise OscarError(
                OscarErrorCode.INVALID_GEOMETRY_INPUT,
                "four_point_reference is required for four_points calibration.",
            )
        if plane_size_mm is None:
            raise OscarError(
                OscarErrorCode.INVALID_GEOMETRY_INPUT,
                "plane_size_mm is required for four_points calibration.",
            )
        plane_width_mm, plane_height_mm = plane_size_mm
        source_points = np.asarray(four_point_reference, dtype=np.float32)
        target_points = np.asarray(
            [
                [0.0, 0.0],
                [plane_width_mm, 0.0],
                [plane_width_mm, plane_height_mm],
                [0.0, plane_height_mm],
            ],
            dtype=np.float32,
        ) * output_px_per_mm
        homography, _ = cv2.findHomography(source_points, target_points, method=0)
        if homography is None or not np.isfinite(homography).all():
            raise OscarError(
                OscarErrorCode.INVALID_GEOMETRY_INPUT,
                "A finite four-point calibration homography could not be computed.",
            )
        projected = cv2.perspectiveTransform(source_points[None, :, :], homography)[0]
        reprojection_error_mm = float(
            np.mean(np.linalg.norm(projected - target_points, axis=1))
            / output_px_per_mm
        )
        if reprojection_error_mm > MAX_REPROJECTION_ERROR_MM:
            raise OscarError(
                OscarErrorCode.HIGH_REPROJECTION_ERROR,
                "Four-point calibration reprojection error exceeds the 0.15 mm limit.",
                details={
                    "reprojection_error_mm": reprojection_error_mm,
                    "threshold_mm": MAX_REPROJECTION_ERROR_MM,
                },
                hint="Use exactly matched corners and verify the known plane dimensions.",
            )
        output_width_px = int(round(plane_width_mm * output_px_per_mm))
        output_height_px = int(round(plane_height_mm * output_px_per_mm))
        calibrated = cv2.warpPerspective(
            image,
            homography,
            (output_width_px, output_height_px),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        preview = render_grid_preview(calibrated, px_per_mm=output_px_per_mm)
        return RectificationResult(
            calibrated_image=calibrated,
            preview_image=preview,
            homography_3x3=homography,
            px_per_mm=output_px_per_mm,
            plane_width_mm=plane_width_mm,
            plane_height_mm=plane_height_mm,
            reprojection_error_mm=reprojection_error_mm,
            scale_uncertainty_mm=1.0 / output_px_per_mm,
            warnings=tuple(warnings),
        )

    detection = detect_calibration_points(
        image,
        method=method,
        paper_size=paper_size,
        printer_scale_factor=printer_scale_factor,
    )
    target_points_px = detection.target_points_mm * output_px_per_mm
    homography, _ = cv2.findHomography(
        detection.source_points_px,
        target_points_px,
        method=0,
    )
    if homography is None or not np.isfinite(homography).all():
        raise OscarError(
            OscarErrorCode.INVALID_GEOMETRY_INPUT,
            "A finite calibration homography could not be computed.",
        )

    projected = cv2.perspectiveTransform(
        detection.source_points_px[None, :, :],
        homography,
    )[0]
    reprojection_error_mm = float(
        np.mean(np.linalg.norm(projected - target_points_px, axis=1)) / output_px_per_mm
    )
    if reprojection_error_mm > MAX_REPROJECTION_ERROR_MM:
        raise OscarError(
            OscarErrorCode.HIGH_REPROJECTION_ERROR,
            "Calibration reprojection error exceeds the 0.15 mm limit.",
            details={
                "reprojection_error_mm": reprojection_error_mm,
                "threshold_mm": MAX_REPROJECTION_ERROR_MM,
                "detected_ids": list(detection.detected_marker_ids),
            },
            hint="Retake the photo with sharper markers and less glare or use a fallback method.",
        )

    output_width_px = int(round(physical_plane_width_mm * output_px_per_mm))
    output_height_px = int(round(physical_plane_height_mm * output_px_per_mm))
    calibrated = cv2.warpPerspective(
        image,
        homography,
        (output_width_px, output_height_px),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    preview = render_grid_preview(calibrated, px_per_mm=output_px_per_mm)
    return RectificationResult(
        calibrated_image=calibrated,
        preview_image=preview,
        homography_3x3=homography,
        px_per_mm=output_px_per_mm,
        plane_width_mm=physical_plane_width_mm,
        plane_height_mm=physical_plane_height_mm,
        reprojection_error_mm=reprojection_error_mm,
        scale_uncertainty_mm=1.0 / output_px_per_mm,
        warnings=tuple(warnings),
    )


def render_grid_preview(image: np.ndarray, *, px_per_mm: float) -> np.ndarray:
    """Render 1 mm lines and emphasized 10 mm lines on a compact PNG image."""
    height_px, width_px = image.shape[:2]
    overlay = image.copy()
    width_mm = width_px / px_per_mm
    height_mm = height_px / px_per_mm
    for x_mm in np.arange(0.0, width_mm + _MM_GRID_STEP / 2.0, _MM_GRID_STEP):
        x_px = min(width_px - 1, int(round(x_mm * px_per_mm)))
        major = round(x_mm / _MAJOR_GRID_STEP_MM) * _MAJOR_GRID_STEP_MM == x_mm
        color = (75, 75, 230) if major else (170, 170, 170)
        cv2.line(overlay, (x_px, 0), (x_px, height_px - 1), color, 1 if major else 1)
    for y_mm in np.arange(0.0, height_mm + _MM_GRID_STEP / 2.0, _MM_GRID_STEP):
        y_px = min(height_px - 1, int(round(y_mm * px_per_mm)))
        major = round(y_mm / _MAJOR_GRID_STEP_MM) * _MAJOR_GRID_STEP_MM == y_mm
        color = (75, 75, 230) if major else (170, 170, 170)
        cv2.line(overlay, (0, y_px), (width_px - 1, y_px), color, 1)
    gridded = cv2.addWeighted(image, 0.72, overlay, 0.28, 0)
    return _resize_preview(gridded)


def pixel_to_cartesian_mm(
    point_xy_px: tuple[float, float],
    *,
    image_height_px: int,
    px_per_mm: float,
) -> tuple[float, float]:
    """Convert a rectified top-left pixel point to Cartesian Y-up millimeters."""
    x_px, y_px = point_xy_px
    return x_px / px_per_mm, (image_height_px - 1 - y_px) / px_per_mm


def _infer_paper_size(plane_size_mm: tuple[float, float] | None) -> PaperSize:
    if plane_size_mm is None:
        return "a4"
    width_mm, height_mm = plane_size_mm
    a4_distance = abs(width_mm - 210.0) + abs(height_mm - 297.0)
    a3_distance = abs(width_mm - 297.0) + abs(height_mm - 420.0)
    return "a3" if a3_distance < a4_distance else "a4"


def _resize_preview(image: np.ndarray) -> np.ndarray:
    height_px, width_px = image.shape[:2]
    scale = min(1.0, PREVIEW_MAX_DIMENSION_PX / max(width_px, height_px))
    if scale >= 1.0:
        return image
    size = (max(1, round(width_px * scale)), max(1, round(height_px * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
