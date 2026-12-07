"""Vector 1:1 ArUco calibration mat generation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas

PaperSize = Literal["a4", "a3"]

PAPER_SIZES_MM: dict[PaperSize, tuple[float, float]] = {
    "a4": (210.0, 297.0),
    "a3": (297.0, 420.0),
}
MARKER_IDS = (0, 1, 2, 3)
MARKER_SIZE_MM = 24.0
MARKER_MARGIN_MM = 10.0
VERIFICATION_BAR_MM = 100.0


def marker_bit_image(marker_id: int) -> np.ndarray:
    """Return the black-module bitmap for a 4X4_50 ArUco marker."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side_pixels = 6
    marker = dictionary.generateImageMarker(marker_id, side_pixels)
    return np.asarray(marker == 0, dtype=bool)


def marker_boxes_top_left(
    paper_size: PaperSize, printer_scale_factor: float = 1.0
) -> dict[int, tuple[float, float, float, float]]:
    """Return marker boxes as (left, top, width, height) in printed millimeters."""
    width_mm, height_mm = PAPER_SIZES_MM[paper_size]
    width_mm *= printer_scale_factor
    height_mm *= printer_scale_factor
    size_mm = MARKER_SIZE_MM * printer_scale_factor
    margin_mm = MARKER_MARGIN_MM * printer_scale_factor
    return {
        0: (margin_mm, margin_mm, size_mm, size_mm),
        1: (width_mm - margin_mm - size_mm, margin_mm, size_mm, size_mm),
        2: (
            width_mm - margin_mm - size_mm,
            height_mm - margin_mm - size_mm,
            size_mm,
            size_mm,
        ),
        3: (margin_mm, height_mm - margin_mm - size_mm, size_mm, size_mm),
    }


def marker_corner_points_mm(
    paper_size: PaperSize, printer_scale_factor: float = 1.0
) -> dict[int, np.ndarray]:
    """Return each marker's top-left, top-right, bottom-right, bottom-left corners."""
    boxes = marker_boxes_top_left(paper_size, printer_scale_factor)
    return {
        marker_id: np.array(
            [
                [left, top],
                [left + width, top],
                [left + width, top + height],
                [left, top + height],
            ],
            dtype=np.float32,
        )
        for marker_id, (left, top, width, height) in boxes.items()
    }


def generate_aruco_mat(
    output_path: str | Path,
    *,
    paper_size: PaperSize = "a4",
    dark_center_inset: bool = False,
) -> Path:
    """Render an exact-size vector PDF with four ArUco corner markers."""
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    width_mm, height_mm = PAPER_SIZES_MM[paper_size]

    canvas = Canvas(
        str(output),
        pagesize=(width_mm * mm, height_mm * mm),
        pageCompression=0,
    )
    canvas.setTitle(f"O.S.C.A.R. {paper_size.upper()} calibration mat")
    canvas.setAuthor("O.S.C.A.R.")
    canvas.setFillColor(white)
    canvas.rect(0, 0, width_mm * mm, height_mm * mm, fill=1, stroke=0)

    if dark_center_inset:
        inset_margin = MARKER_MARGIN_MM + MARKER_SIZE_MM + 4.0
        canvas.setFillColor(HexColor("#222222"))
        canvas.rect(
            inset_margin * mm,
            inset_margin * mm,
            (width_mm - 2.0 * inset_margin) * mm,
            (height_mm - 2.0 * inset_margin) * mm,
            fill=1,
            stroke=0,
        )

    for marker_id, (left, top, marker_width, marker_height) in marker_boxes_top_left(
        paper_size
    ).items():
        _draw_vector_marker(
            canvas,
            marker_id=marker_id,
            left_mm=left,
            bottom_mm=height_mm - top - marker_height,
            width_mm=marker_width,
            height_mm=marker_height,
        )

    _draw_verification_bar(canvas, width_mm=width_mm)
    canvas.save()
    return output


def _draw_vector_marker(
    canvas: Canvas,
    *,
    marker_id: int,
    left_mm: float,
    bottom_mm: float,
    width_mm: float,
    height_mm: float,
) -> None:
    bits = marker_bit_image(marker_id)
    module_width_mm = width_mm / bits.shape[1]
    module_height_mm = height_mm / bits.shape[0]
    canvas.setFillColor(white)
    canvas.rect(left_mm * mm, bottom_mm * mm, width_mm * mm, height_mm * mm, fill=1, stroke=0)
    canvas.setFillColor(black)
    for row_index, column_index in np.argwhere(bits):
        canvas.rect(
            (left_mm + column_index * module_width_mm) * mm,
            (bottom_mm + (bits.shape[0] - row_index - 1) * module_height_mm) * mm,
            module_width_mm * mm,
            module_height_mm * mm,
            fill=1,
            stroke=0,
        )


def _draw_verification_bar(canvas: Canvas, *, width_mm: float) -> None:
    left_mm = (width_mm - VERIFICATION_BAR_MM) / 2.0
    baseline_mm = 16.0
    canvas.setStrokeColor(black)
    canvas.setLineWidth(0.6)
    canvas.line(
        left_mm * mm,
        baseline_mm * mm,
        (left_mm + VERIFICATION_BAR_MM) * mm,
        baseline_mm * mm,
    )
    for x_mm in (left_mm, left_mm + VERIFICATION_BAR_MM):
        canvas.line(x_mm * mm, (baseline_mm - 3.0) * mm, x_mm * mm, (baseline_mm + 3.0) * mm)
    canvas.setFillColor(black)
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(
        (width_mm / 2.0) * mm,
        (baseline_mm + 4.0) * mm,
        f"{VERIFICATION_BAR_MM:.1f} mm printer-scale check",
    )
