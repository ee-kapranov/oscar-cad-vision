"""Align orthographic CAD contours to a rectified photo and measure visual drift."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from oscar_vision.extraction.segment import segment_part

_MINIMUM_PASS_IOU = 0.98
_ASPECT_RATIO_TOLERANCE = 0.01


@dataclass(frozen=True)
class CadComparison:
    """Native comparison metrics and the color-coded overlay."""

    iou: float
    mean_contour_error_mm: float
    max_contour_error_mm: float
    worst_deviation_point_mm: tuple[float, float]
    passed: bool
    overlay_image: NDArray[np.uint8]


def compare_cad_images(
    photo: NDArray[np.uint8],
    cad_render: NDArray[np.uint8],
    *,
    px_per_mm: float,
    threshold_mm: float,
    max_rotation_deg: float = 5.0,
    max_translation_mm: float = 10.0,
) -> CadComparison:
    """Compare filled photo and CAD outer/inner contours in rectified coordinates."""
    if px_per_mm <= 0.0 or threshold_mm <= 0.0:
        raise ValueError("positive scale and threshold values are required")
    photo_aspect = photo.shape[1] / photo.shape[0]
    cad_aspect = cad_render.shape[1] / cad_render.shape[0]
    if abs(cad_aspect / photo_aspect - 1.0) > _ASPECT_RATIO_TOLERANCE:
        raise ValueError(
            "CAD render aspect ratio does not match the calibrated plane "
            f"({cad_aspect:.6f} != {photo_aspect:.6f})"
        )
    photo_mask = segment_part(photo, polarity="auto").mask
    cad_mask = _extract_cad_mask(cad_render, photo_mask.shape)
    aligned_cad, transform = _align_outer_contours(
        cad_mask,
        photo_mask,
        px_per_mm=px_per_mm,
        max_rotation_deg=max_rotation_deg,
        max_translation_mm=max_translation_mm,
    )
    intersection = np.count_nonzero(photo_mask & aligned_cad)
    union = np.count_nonzero(photo_mask | aligned_cad)
    iou = float(intersection / union) if union else 1.0

    photo_boundary = _boundary(photo_mask)
    cad_boundary = _boundary(aligned_cad)
    mean_error, max_error = _contour_errors(
        photo_boundary, cad_boundary, px_per_mm=px_per_mm
    )
    worst_point = _worst_deviation_point(
        photo_mask,
        aligned_cad,
        photo_boundary,
        cad_boundary,
        px_per_mm=px_per_mm,
    )
    overlay = _render_overlay(
        photo,
        photo_boundary,
        cad_boundary,
        tolerance_px=max(1.0, threshold_mm * px_per_mm),
    )
    return CadComparison(
        iou=iou,
        mean_contour_error_mm=mean_error,
        max_contour_error_mm=max_error,
        worst_deviation_point_mm=worst_point,
        passed=iou >= _MINIMUM_PASS_IOU and max_error <= threshold_mm,
        overlay_image=overlay,
    )


def _extract_cad_mask(
    render: NDArray[np.uint8],
    target_shape: tuple[int, int],
) -> NDArray[np.bool_]:
    gray = cv2.cvtColor(render, cv2.COLOR_BGR2GRAY) if render.ndim == 3 else render.copy()
    if gray.shape != target_shape:
        gray = cv2.resize(gray, (target_shape[1], target_shape[0]), cv2.INTER_AREA)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or not contours:
        raise ValueError("CAD render does not contain a closed contour")
    nodes = hierarchy[0]
    external = [index for index, node in enumerate(nodes) if node[3] < 0]
    if not external:
        raise ValueError("CAD render does not contain an external contour")
    outer_index = max(external, key=lambda index: cv2.contourArea(contours[index]))
    mask = np.zeros(target_shape, dtype=np.uint8)
    cv2.drawContours(mask, contours, outer_index, 255, cv2.FILLED)
    outer_area = cv2.contourArea(contours[outer_index])
    for index, node in enumerate(nodes):
        area = cv2.contourArea(contours[index])
        is_nested_hole = node[3] == outer_index and area < 0.5 * outer_area
        if index != outer_index and (node[3] < 0 or is_nested_hole):
            cv2.drawContours(mask, contours, index, 0, cv2.FILLED)
    return mask != 0


def _align_outer_contours(
    cad_mask: NDArray[np.bool_],
    photo_mask: NDArray[np.bool_],
    *,
    px_per_mm: float,
    max_rotation_deg: float,
    max_translation_mm: float,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    cad_contour = _largest_contour(cad_mask)
    photo_contour = _largest_contour(photo_mask)
    cad_center = np.asarray(cad_contour.reshape(-1, 2).mean(axis=0), dtype=np.float64)
    photo_center = np.asarray(photo_contour.reshape(-1, 2).mean(axis=0), dtype=np.float64)
    translation = photo_center - cad_center
    translation_limit_px = max_translation_mm * px_per_mm
    translation_length = float(np.linalg.norm(translation))
    if translation_length > translation_limit_px:
        translation = (
            translation * (translation_limit_px / translation_length)
            if translation_limit_px > 0.0
            else np.zeros(2, dtype=np.float64)
        )
    if max_rotation_deg == 0.0:
        angles = (0.0,)
    else:
        step = min(0.5, max_rotation_deg / 20.0)
        angles = tuple(np.arange(-max_rotation_deg, max_rotation_deg + step / 2.0, step))

    best_iou = -1.0
    best_mask = cad_mask
    best_transform = np.array([[1.0, 0.0, translation[0]], [0.0, 1.0, translation[1]]])
    for angle in angles:
        transform = cv2.getRotationMatrix2D(tuple(cad_center), float(angle), 1.0)
        transform[:, 2] += translation
        aligned = cv2.warpAffine(
            cad_mask.astype(np.uint8),
            transform,
            (cad_mask.shape[1], cad_mask.shape[0]),
            flags=cv2.INTER_NEAREST,
        ).astype(bool)
        score = _mask_iou(
            _outer_mask(aligned),
            _outer_mask(photo_mask),
        )
        if score > best_iou:
            best_iou = score
            best_mask = aligned
            best_transform = transform
    return best_mask, best_transform


def _largest_contour(mask: NDArray[np.bool_]) -> NDArray[np.int32]:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("filled contour mask is empty")
    return max(contours, key=cv2.contourArea)


def _outer_mask(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    result = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(result, [_largest_contour(mask)], -1, 255, cv2.FILLED)
    return result != 0


def _mask_iou(left: NDArray[np.bool_], right: NDArray[np.bool_]) -> float:
    union = np.count_nonzero(left | right)
    return float(np.count_nonzero(left & right) / union) if union else 1.0


def _boundary(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    source = mask.astype(np.uint8)
    eroded = cv2.erode(source, np.ones((3, 3), dtype=np.uint8))
    return (source != eroded)


def _contour_errors(
    photo_boundary: NDArray[np.bool_],
    cad_boundary: NDArray[np.bool_],
    *,
    px_per_mm: float,
) -> tuple[float, float]:
    if not np.any(photo_boundary) or not np.any(cad_boundary):
        raise ValueError("photo and CAD contours must both be non-empty")
    photo_distance = cv2.distanceTransform((~photo_boundary).astype(np.uint8), cv2.DIST_L2, 5)
    cad_distance = cv2.distanceTransform((~cad_boundary).astype(np.uint8), cv2.DIST_L2, 5)
    errors = np.concatenate((cad_distance[photo_boundary], photo_distance[cad_boundary]))
    return float(errors.mean() / px_per_mm), float(errors.max() / px_per_mm)


def _worst_deviation_point(
    photo_mask: NDArray[np.bool_],
    cad_mask: NDArray[np.bool_],
    photo_boundary: NDArray[np.bool_],
    cad_boundary: NDArray[np.bool_],
    *,
    px_per_mm: float,
) -> tuple[float, float]:
    photo_distance = cv2.distanceTransform((~photo_boundary).astype(np.uint8), cv2.DIST_L2, 5)
    cad_distance = cv2.distanceTransform((~cad_boundary).astype(np.uint8), cv2.DIST_L2, 5)
    photo_errors = cad_distance[photo_boundary]
    cad_errors = photo_distance[cad_boundary]
    maximum = max(float(photo_errors.max()), float(cad_errors.max()))
    mismatch = np.logical_xor(photo_mask, cad_mask)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mismatch.astype(np.uint8)
    )
    if component_count > 1:
        component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        selected = np.argwhere(labels == component)
    else:
        photo_points = np.argwhere(photo_boundary & (cad_distance >= maximum * 0.75))
        cad_points = np.argwhere(cad_boundary & (photo_distance >= maximum * 0.75))
        selected = np.vstack((photo_points, cad_points))
    y_px, x_px = selected.mean(axis=0)
    height_px = photo_boundary.shape[0]
    return float(x_px / px_per_mm), float((height_px - 1 - y_px) / px_per_mm)


def _render_overlay(
    photo: NDArray[np.uint8],
    photo_boundary: NDArray[np.bool_],
    cad_boundary: NDArray[np.bool_],
    *,
    tolerance_px: float,
) -> NDArray[np.uint8]:
    overlay = cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR) if photo.ndim == 2 else photo.copy()
    photo_distance = cv2.distanceTransform((~photo_boundary).astype(np.uint8), cv2.DIST_L2, 5)
    cad_distance = cv2.distanceTransform((~cad_boundary).astype(np.uint8), cv2.DIST_L2, 5)
    matched_photo = photo_boundary & (cad_distance <= tolerance_px)
    matched_cad = cad_boundary & (photo_distance <= tolerance_px)
    mismatched = (photo_boundary | cad_boundary) & ~(matched_photo | matched_cad)
    overlay[matched_photo | matched_cad] = (0, 255, 0)
    overlay[mismatched] = (0, 0, 255)
    return overlay
