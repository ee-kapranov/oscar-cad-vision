"""Fit calibrated outer contours as stable line and arc primitives."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from oscar_vision.calibration.rectify import pixel_to_cartesian_mm
from oscar_vision.schemas import OutlineArcSegment, OutlineLineSegment, OutlineSegment, PointMM

_ORTHOGONAL_TOLERANCE_DEG = 1.5


@dataclass(frozen=True)
class _PrimitiveFit:
    kind: str
    start_px: NDArray[np.float64]
    end_px: NDArray[np.float64]
    center_px: NDArray[np.float64] | None
    radius_px: float | None
    fit_error_px: float
    confidence: float


def fit_outer_contour(
    contour: NDArray[np.int32],
    *,
    image_height_px: int,
    px_per_mm: float,
) -> list[OutlineSegment]:
    """Decompose a contour into lines and circular arcs with deterministic IDs."""
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3 or px_per_mm <= 0.0:
        raise ValueError("a contour with at least three points and a positive scale is required")
    perimeter = float(cv2.arcLength(points.astype(np.float32).reshape(-1, 1, 2), True))
    epsilon = max(0.08 * px_per_mm, perimeter * 0.0012)
    polygon = np.asarray(
        cv2.approxPolyDP(contour, epsilon, True),
        dtype=np.int32,
    ).reshape(-1, 2)
    if len(polygon) < 3:
        polygon = points.astype(np.int32)[:: max(1, len(points) // 4)]
    polygon = _canonicalize_polygon(polygon)
    primitives = _decompose_polygon(points, polygon, px_per_mm)

    output: list[OutlineSegment] = []
    for index, primitive in enumerate(primitives, start=1):
        feature_id = f"E{index}"
        start_mm = _point_mm(primitive.start_px, image_height_px, px_per_mm)
        end_mm = _point_mm(primitive.end_px, image_height_px, px_per_mm)
        if primitive.kind == "line":
            length_mm = float(np.linalg.norm(end_mm - start_mm))
            output.append(
                OutlineLineSegment(
                    type="line",
                    feature_id=feature_id,
                    start_mm=PointMM(x=float(start_mm[0]), y=float(start_mm[1])),
                    end_mm=PointMM(x=float(end_mm[0]), y=float(end_mm[1])),
                    raw_mm=length_mm,
                    snapped_mm=length_mm,
                    confidence=primitive.confidence,
                    fit_error_max_mm=primitive.fit_error_px / px_per_mm,
                )
            )
            continue

        assert primitive.center_px is not None
        assert primitive.radius_px is not None
        center_mm = _point_mm(primitive.center_px, image_height_px, px_per_mm)
        start_angle = float(
            np.degrees(np.arctan2(start_mm[1] - center_mm[1], start_mm[0] - center_mm[0]))
        )
        end_angle = float(
            np.degrees(np.arctan2(end_mm[1] - center_mm[1], end_mm[0] - center_mm[0]))
        )
        radius_mm = primitive.radius_px / px_per_mm
        output.append(
            OutlineArcSegment(
                type="arc",
                feature_id=feature_id,
                center_mm=PointMM(x=float(center_mm[0]), y=float(center_mm[1])),
                start_mm=PointMM(x=float(start_mm[0]), y=float(start_mm[1])),
                end_mm=PointMM(x=float(end_mm[0]), y=float(end_mm[1])),
                raw_mm=radius_mm,
                snapped_mm=radius_mm,
                confidence=primitive.confidence,
                start_angle_deg=start_angle,
                end_angle_deg=end_angle,
                fit_error_max_mm=primitive.fit_error_px / px_per_mm,
            )
        )
    return output


def taubin_circle_fit(points: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Fit a circle using Taubin's algebraically stable constrained formulation."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    z = np.sum(centered * centered, axis=1)
    design = np.column_stack((z, centered[:, 0], centered[:, 1], np.ones(len(points))))
    _, _, vectors = np.linalg.svd(design, full_matrices=False)
    coefficients = vectors[-1]
    if abs(coefficients[0]) < 1e-12:
        raise ValueError("circle fit is algebraically degenerate")
    center = -coefficients[1:3] / (2.0 * coefficients[0])
    radius_squared = np.sum(center * center) - coefficients[3] / coefficients[0]
    if radius_squared <= 0.0:
        raise ValueError("circle fit produced a non-positive radius")
    return center + centroid, float(np.sqrt(radius_squared))


def kasa_circle_fit(points: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Fit a circle by Kasa's least-squares linearization."""
    x = points[:, 0]
    y = points[:, 1]
    z = x * x + y * y
    matrix = np.column_stack((2.0 * x, 2.0 * y, np.ones(len(points))))
    center_x, center_y, offset = np.linalg.lstsq(matrix, z, rcond=None)[0]
    radius_squared = center_x * center_x + center_y * center_y + offset
    if radius_squared <= 0.0:
        raise ValueError("circle fit produced a non-positive radius")
    return np.array([center_x, center_y]), float(np.sqrt(radius_squared))


def _decompose_polygon(
    contour: NDArray[np.float64],
    polygon: NDArray[np.int32],
    px_per_mm: float,
) -> list[_PrimitiveFit]:
    vertices = polygon.astype(np.float64)
    edge_lengths = np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1)
    line_threshold = max(5.0 * px_per_mm, 0.20 * float(np.ptp(vertices, axis=0).min()))
    line_edges = edge_lengths >= line_threshold
    if not np.any(line_edges):
        try:
            center, radius = taubin_circle_fit(contour)
        except (np.linalg.LinAlgError, ValueError):
            center, radius = kasa_circle_fit(contour)
        error = float(np.max(np.abs(np.linalg.norm(contour - center, axis=1) - radius)))
        return [
            _PrimitiveFit(
                "arc",
                contour[0],
                contour[-1],
                center,
                radius,
                error,
                _fit_confidence(error, px_per_mm),
            )
        ]

    first_line = int(np.flatnonzero(line_edges)[0])
    vertices = np.roll(vertices, -first_line, axis=0)
    line_edges = np.roll(line_edges, -first_line)
    primitives: list[_PrimitiveFit] = []
    arc_points: list[NDArray[np.float64]] = []
    for edge_index, is_line in enumerate(line_edges):
        start = vertices[edge_index]
        end = vertices[(edge_index + 1) % len(vertices)]
        if is_line:
            if arc_points:
                primitives.append(_fit_arc(arc_points, end=start, px_per_mm=px_per_mm))
                arc_points = []
            line_start, line_end = _snap_line_orthogonal(start, end)
            sample_points = _contour_range(contour, line_start, line_end)
            primitive = _fit_line(sample_points, line_start, line_end, px_per_mm)
            primitives.append(primitive)
        else:
            if not arc_points:
                arc_points.append(start)
            arc_points.append(end)
    if arc_points:
        next_start = primitives[0].start_px if primitives else vertices[0]
        primitives.append(
            _fit_arc(arc_points, end=next_start, px_per_mm=px_per_mm)
        )
    return primitives


def _fit_line(
    contour: NDArray[np.float64],
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    px_per_mm: float,
) -> _PrimitiveFit:
    vector = end - start
    denominator = float(np.dot(vector, vector))
    if denominator == 0.0:
        error = 0.0
    else:
        offsets = contour - start
        distances = np.abs(
            (vector[0] * offsets[:, 1] - vector[1] * offsets[:, 0])
            / np.sqrt(denominator)
        )
        projections = np.dot(contour - start, vector) / denominator
        samples = (projections >= -0.02) & (projections <= 1.02)
        error = float(np.max(distances[samples])) if np.any(samples) else 0.0
    return _PrimitiveFit(
        "line",
        start,
        end,
        None,
        None,
        error,
        _fit_confidence(error, px_per_mm),
    )


def _fit_arc(
    points: list[NDArray[np.float64]],
    *,
    end: NDArray[np.float64],
    px_per_mm: float,
) -> _PrimitiveFit:
    samples = np.asarray(points, dtype=np.float64)
    if len(samples) == 1:
        samples = np.vstack((samples, end))
    try:
        center, radius = taubin_circle_fit(samples)
    except (np.linalg.LinAlgError, ValueError):
        try:
            center, radius = kasa_circle_fit(samples)
        except (np.linalg.LinAlgError, ValueError):
            center = (samples[0] + samples[-1]) / 2.0
            radius = max(float(np.linalg.norm(samples[0] - center)), 1e-6)
    residuals = np.linalg.norm(samples - center, axis=1) - radius
    error = float(np.max(np.abs(residuals)))
    return _PrimitiveFit(
        "arc",
        samples[0],
        end,
        center,
        radius,
        error,
        _fit_confidence(error, px_per_mm),
    )


def _contour_range(
    contour: NDArray[np.float64],
    start: NDArray[np.float64],
    end: NDArray[np.float64],
) -> NDArray[np.float64]:
    nearest_start = int(np.argmin(np.sum((contour - start) ** 2, axis=1)))
    nearest_end = int(np.argmin(np.sum((contour - end) ** 2, axis=1)))
    if nearest_start <= nearest_end:
        return contour[nearest_start : nearest_end + 1]
    return np.vstack((contour[nearest_start:], contour[: nearest_end + 1]))


def _canonicalize_polygon(polygon: NDArray[np.int32]) -> NDArray[np.int32]:
    scores = polygon[:, 0] + polygon[:, 1]
    start = int(np.argmin(scores))
    canonical = np.roll(polygon, -start, axis=0)
    return canonical


def _snap_line_orthogonal(
    start: NDArray[np.float64],
    end: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    angle = float(np.degrees(np.arctan2(end[1] - start[1], end[0] - start[0]))) % 180.0
    distances = (angle, abs(angle - 90.0), 180.0 - angle)
    nearest = int(np.argmin(distances))
    if distances[nearest] > _ORTHOGONAL_TOLERANCE_DEG:
        return start, end
    snapped_end = end.copy()
    if nearest in (0, 2):
        snapped_end[1] = start[1]
    else:
        snapped_end[0] = start[0]
    return start, snapped_end


def _fit_confidence(error_px: float, px_per_mm: float) -> float:
    error_mm = error_px / px_per_mm
    return float(np.clip(np.exp(-error_mm / 0.25), 0.0, 1.0))


def _point_mm(
    point: NDArray[np.float64],
    image_height_px: int,
    px_per_mm: float,
) -> NDArray[np.float64]:
    return np.asarray(
        pixel_to_cartesian_mm(
            (float(point[0]), float(point[1])),
            image_height_px=image_height_px,
            px_per_mm=px_per_mm,
        )
    )
