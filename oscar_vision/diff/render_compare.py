"""Model viewport render inspection and before/after visual diffing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

_BLANK_FOREGROUND_THRESHOLD = 0.002


@dataclass(frozen=True)
class RenderInspection:
    width_px: int
    height_px: int
    foreground_fraction: float
    edge_density: float
    is_blank: bool
    bbox_norm: tuple[float, float, float, float] | None


@dataclass(frozen=True)
class DiffRegionCrop:
    region_id: str
    bbox_px: tuple[int, int, int, int]
    area_fraction: float
    crop_bgr: NDArray[np.uint8]


@dataclass(frozen=True)
class RenderDiffResult:
    changed_fraction: float
    mean_abs_diff: float
    max_abs_diff: int
    identical: bool
    regions: list[DiffRegionCrop]


def inspect_single_render(image_bgr: NDArray[np.uint8]) -> RenderInspection:
    """Measure foreground coverage, edge density, and blank-viewport status."""
    if image_bgr.ndim != 3 or image_bgr.shape[0] < 8 or image_bgr.shape[1] < 8:
        raise ValueError("Render image must be a color image at least 8x8 pixels.")

    height_px, width_px = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Estimate background color from image border pixels
    border = np.concatenate(
        [gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]]
    )
    bg_median = float(np.median(border))
    fg_mask = np.abs(gray.astype(np.float32) - bg_median) > 12.0
    fg_fraction = float(fg_mask.mean())

    edges = cv2.Canny(gray, 50, 150)
    edge_density = float((edges > 0).mean())

    bbox_norm: tuple[float, float, float, float] | None = None
    if fg_fraction >= _BLANK_FOREGROUND_THRESHOLD:
        ys, xs = np.where(fg_mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bbox_norm = (
            round(x0 / width_px, 4),
            round(y0 / height_px, 4),
            round((x1 - x0) / width_px, 4),
            round((y1 - y0) / height_px, 4),
        )

    return RenderInspection(
        width_px=width_px,
        height_px=height_px,
        foreground_fraction=round(fg_fraction, 5),
        edge_density=round(edge_density, 5),
        is_blank=fg_fraction < _BLANK_FOREGROUND_THRESHOLD,
        bbox_norm=bbox_norm,
    )


def compare_render_pair(
    render_bgr: NDArray[np.uint8],
    baseline_bgr: NDArray[np.uint8],
    *,
    diff_threshold: int = 12,
    max_regions: int = 6,
) -> RenderDiffResult:
    """Compare two CAD renders and emit compact highlighted crops for changed zones."""
    if render_bgr.shape[:2] != baseline_bgr.shape[:2]:
        baseline_bgr = cv2.resize(
            baseline_bgr,
            (render_bgr.shape[1], render_bgr.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    height_px, width_px = render_bgr.shape[:2]
    diff = cv2.absdiff(render_bgr, baseline_bgr)
    diff_gray = diff.max(axis=2)
    changed_mask = (diff_gray >= diff_threshold).astype(np.uint8) * 255

    changed_fraction = float((changed_mask > 0).mean())
    mean_abs_diff = float(diff_gray.mean())
    max_abs_diff = int(diff_gray.max())
    identical = changed_fraction == 0.0

    regions: list[DiffRegionCrop] = []
    if not identical:
        kernel = np.ones((7, 7), np.uint8)
        dilated = cv2.dilate(changed_mask, kernel, iterations=2)
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        image_area = float(width_px * height_px)
        boxes = [cv2.boundingRect(c) for c in contours]
        boxes.sort(key=lambda b: -(b[2] * b[3]))
        pad = max(8, int(min(width_px, height_px) * 0.02))
        for idx, (x, y, w, h) in enumerate(boxes[:max_regions], start=1):
            if w * h < 16:
                continue
            px0 = max(0, x - pad)
            py0 = max(0, y - pad)
            px1 = min(width_px, x + w + pad)
            py1 = min(height_px, y + h + pad)
            crop = render_bgr[py0:py1, px0:px1].copy()
            # Highlight changed pixels subtly in red on the crop
            crop_mask = changed_mask[py0:py1, px0:px1] > 0
            crop[crop_mask] = np.clip(
                crop[crop_mask].astype(np.int32) // 2 + np.array([0, 0, 127]),
                0,
                255,
            ).astype(np.uint8)
            regions.append(
                DiffRegionCrop(
                    region_id=f"R{idx}",
                    bbox_px=(px0, py0, px1 - px0, py1 - py0),
                    area_fraction=round(((px1 - px0) * (py1 - py0)) / image_area, 5),
                    crop_bgr=crop,
                )
            )

    return RenderDiffResult(
        changed_fraction=round(changed_fraction, 5),
        mean_abs_diff=round(mean_abs_diff, 3),
        max_abs_diff=max_abs_diff,
        identical=identical,
        regions=regions,
    )
