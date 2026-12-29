"""Uncalibrated sketch and dimension-photo layout/ROI extraction."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SketchHole:
    center_nx: float
    center_ny: float
    diameter_ratio: float
    confidence: float


@dataclass(frozen=True)
class DimensionCrop:
    crop_id: str
    bbox_px: tuple[int, int, int, int]
    image_bgr: NDArray[np.uint8]
    area_fraction: float


@dataclass(frozen=True)
class SketchAnalysis:
    width_px: int
    height_px: int
    aspect_ratio: float
    outline_bbox_norm: tuple[float, float, float, float] | None
    contour_vertex_count: int
    holes: list[SketchHole]
    symmetry_horizontal: float
    symmetry_vertical: float
    dimension_crops: list[DimensionCrop]


def _merge_boxes(
    boxes: list[tuple[int, int, int, int]],
    *,
    gap_px: int,
) -> list[tuple[int, int, int, int]]:
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        next_boxes: list[tuple[int, int, int, int]] = []
        while merged:
            ax, ay, aw, ah = merged.pop(0)
            ax2, ay2 = ax + aw, ay + ah
            rest: list[tuple[int, int, int, int]] = []
            for bx, by, bw, bh in merged:
                bx2, by2 = bx + bw, by + bh
                overlap_x = ax - gap_px <= bx2 and bx - gap_px <= ax2
                overlap_y = ay - gap_px <= by2 and by - gap_px <= ay2
                if overlap_x and overlap_y:
                    nx = min(ax, bx)
                    ny = min(ay, by)
                    ax2 = max(ax2, bx2)
                    ay2 = max(ay2, by2)
                    ax, ay = nx, ny
                    aw, ah = ax2 - ax, ay2 - ay
                    changed = True
                else:
                    rest.append((bx, by, bw, bh))
            next_boxes.append((ax, ay, aw, ah))
            merged = rest
        merged = next_boxes
    return merged


def _detect_symmetry(binary: NDArray[np.uint8]) -> tuple[float, float]:
    if binary.size == 0 or not np.any(binary):
        return 0.0, 0.0
    ys, xs = np.where(binary > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    roi = (binary[y0:y1, x0:x1] > 0).astype(np.float32)
    total = float(roi.sum())
    if total <= 0.0:
        return 0.0, 0.0
    flip_h = np.fliplr(roi)
    flip_v = np.flipud(roi)
    iou_h = float(np.logical_and(roi > 0, flip_h > 0).sum()) / float(
        np.logical_or(roi > 0, flip_h > 0).sum()
    )
    iou_v = float(np.logical_and(roi > 0, flip_v > 0).sum()) / float(
        np.logical_or(roi > 0, flip_v > 0).sum()
    )
    return round(iou_h, 3), round(iou_v, 3)


def analyze_sketch(
    image_bgr: NDArray[np.uint8],
    *,
    max_crops: int = 8,
) -> SketchAnalysis:
    """Extract normalized outline/hole topology and compact annotation crops."""
    if image_bgr.ndim != 3 or image_bgr.shape[0] < 16 or image_bgr.shape[1] < 16:
        raise ValueError("Sketch image must be a color image at least 16x16 pixels.")

    height_px, width_px = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    inv = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        8,
    )

    contours, hierarchy = cv2.findContours(
        inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    image_area = float(width_px * height_px)
    outer_contour: NDArray[np.int32] | None = None
    outer_idx = -1
    best_area = 0.0
    for idx, cnt in enumerate(contours):
        area = float(cv2.contourArea(cnt))
        if area > best_area and area < 0.92 * image_area:
            best_area = area
            outer_contour = cnt
            outer_idx = idx

    outline_bbox_norm: tuple[float, float, float, float] | None = None
    vertex_count = 0
    holes: list[SketchHole] = []
    if outer_contour is not None and best_area > 0.002 * image_area:
        ox, oy, ow, oh = cv2.boundingRect(outer_contour)
        outline_bbox_norm = (
            round(ox / width_px, 4),
            round(oy / height_px, 4),
            round(ow / width_px, 4),
            round(oh / height_px, 4),
        )
        peri = cv2.arcLength(outer_contour, True)
        approx = cv2.approxPolyDP(outer_contour, 0.015 * peri, True)
        vertex_count = len(approx)

        hier = hierarchy[0] if hierarchy is not None else None
        ref_dim = float(max(ow, oh, 1))
        for idx, cnt in enumerate(contours):
            if idx == outer_idx:
                continue
            area = float(cv2.contourArea(cnt))
            if area < 25.0 or area > 0.45 * best_area:
                continue
            peri_c = cv2.arcLength(cnt, True)
            if peri_c <= 0.0:
                continue
            circularity = 4.0 * np.pi * area / (peri_c * peri_c)
            if circularity < 0.65:
                continue
            if hier is not None and hier[idx][3] != outer_idx:
                # Also accept clear circles inside the outer bbox even if contour isn't closed
                cx_r, cy_r, cw_r, ch_r = cv2.boundingRect(cnt)
                inside = (
                    ox <= cx_r
                    and oy <= cy_r
                    and cx_r + cw_r <= ox + ow
                    and cy_r + ch_r <= oy + oh
                )
                if not inside:
                    continue
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            holes.append(
                SketchHole(
                    center_nx=round(float(cx) / width_px, 4),
                    center_ny=round(1.0 - float(cy) / height_px, 4),
                    diameter_ratio=round(float(2.0 * radius) / ref_dim, 4),
                    confidence=round(min(1.0, float(circularity)), 3),
                )
            )

    # Extract compact candidate label/dimension ROIs (small/medium connected components)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    raw_boxes: list[tuple[int, int, int, int]] = []
    min_dim = max(4, int(min(width_px, height_px) * 0.006))
    max_box_w = int(width_px * 0.35)
    max_box_h = int(height_px * 0.18)
    for label_idx in range(1, num_labels):
        x, y, w, h, area = (int(v) for v in stats[label_idx])
        if area < 12 or w < min_dim or h < min_dim:
            continue
        if w > max_box_w or h > max_box_h:
            continue
        # Skip large structural segments/circles that are likely geometry rather than glyphs
        if w > int(width_px * 0.25) and h > int(height_px * 0.12):
            continue
        raw_boxes.append((x, y, w, h))

    gap = max(6, int(min(width_px, height_px) * 0.015))
    merged_boxes = _merge_boxes(raw_boxes, gap_px=gap)
    # Prefer compact text-like groups over huge merged regions
    filtered_boxes = [
        (x, y, w, h)
        for (x, y, w, h) in merged_boxes
        if (w * h) <= 0.12 * image_area and max(w, h) >= min_dim * 2
    ]
    filtered_boxes.sort(key=lambda b: (b[1] // 24, b[0]))

    pad = max(6, int(min(width_px, height_px) * 0.012))
    dimension_crops: list[DimensionCrop] = []
    for idx, (x, y, w, h) in enumerate(filtered_boxes[:max_crops], start=1):
        px0 = max(0, x - pad)
        py0 = max(0, y - pad)
        px1 = min(width_px, x + w + pad)
        py1 = min(height_px, y + h + pad)
        crop_img = image_bgr[py0:py1, px0:px1].copy()
        dimension_crops.append(
            DimensionCrop(
                crop_id=f"D{idx}",
                bbox_px=(px0, py0, px1 - px0, py1 - py0),
                image_bgr=crop_img,
                area_fraction=round(((px1 - px0) * (py1 - py0)) / image_area, 5),
            )
        )

    sym_h, sym_v = _detect_symmetry(inv)
    return SketchAnalysis(
        width_px=width_px,
        height_px=height_px,
        aspect_ratio=round(width_px / height_px, 4),
        outline_bbox_norm=outline_bbox_norm,
        contour_vertex_count=vertex_count,
        holes=holes,
        symmetry_horizontal=sym_h,
        symmetry_vertical=sym_v,
        dimension_crops=dimension_crops,
    )
