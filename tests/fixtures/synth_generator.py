"""Deterministic synthetic calibration-photo fixtures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from oscar_vision.calibration.aruco_mat import (
    MARKER_IDS,
    PAPER_SIZES_MM,
    PaperSize,
    marker_bit_image,
    marker_boxes_top_left,
)


@dataclass(frozen=True)
class SyntheticCalibrationFixture:
    output_path: Path
    plane_size_mm: tuple[float, float]
    nominal_px_per_mm: float
    tilt_deg: float
    photo_homography: np.ndarray
    part_bbox_mm: tuple[float, float, float, float]


@dataclass(frozen=True)
class SyntheticBracketFixture:
    image: np.ndarray
    output_path: Path
    px_per_mm: float
    outer_size_mm: tuple[float, float]
    corner_radius_mm: float
    hole_diameter_mm: float
    slot_length_mm: float
    slot_width_mm: float


def render_synthetic_bracket(
    output_path: str | Path | None = None,
    *,
    px_per_mm: float = 4.0,
    part_level: int = 45,
    background_level: int = 245,
) -> SyntheticBracketFixture:
    """Render a centered 60x40 mm rounded bracket with known holes and a slot."""
    scale = px_per_mm
    image_size_px = (round(90.0 * scale), round(70.0 * scale))
    image = np.full(
        (image_size_px[1], image_size_px[0], 3),
        background_level,
        dtype=np.uint8,
    )
    left = round(15.0 * scale)
    top = round(15.0 * scale)
    width = round(60.0 * scale)
    height = round(40.0 * scale)
    radius = round(5.0 * scale)
    color = (part_level, part_level, part_level)
    cv2.rectangle(image, (left + radius, top), (left + width - radius, top + height), color, -1)
    cv2.rectangle(image, (left, top + radius), (left + width, top + height - radius), color, -1)
    for center in (
        (left + radius, top + radius),
        (left + width - radius, top + radius),
        (left + radius, top + height - radius),
        (left + width - radius, top + height - radius),
    ):
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)

    hole_color = (background_level, background_level, background_level)
    for x_mm, y_mm in ((25.0, 25.0), (65.0, 25.0), (25.0, 45.0), (65.0, 45.0)):
        cv2.circle(
            image,
            (round(x_mm * scale), round(y_mm * scale)),
            round(2.1 * scale),
            hole_color,
            -1,
            cv2.LINE_AA,
        )
    slot_center = (round(45.0 * scale), round(35.0 * scale))
    slot_half_straight = round(5.0 * scale)
    slot_radius = round(2.5 * scale)
    cv2.rectangle(
        image,
        (slot_center[0] - slot_half_straight, slot_center[1] - slot_radius),
        (slot_center[0] + slot_half_straight, slot_center[1] + slot_radius),
        hole_color,
        -1,
    )
    cv2.circle(
        image,
        (slot_center[0] - slot_half_straight, slot_center[1]),
        slot_radius,
        hole_color,
        -1,
        cv2.LINE_AA,
    )
    cv2.circle(
        image,
        (slot_center[0] + slot_half_straight, slot_center[1]),
        slot_radius,
        hole_color,
        -1,
        cv2.LINE_AA,
    )
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), image):
            raise OSError(f"could not write synthetic fixture: {output}")
    else:
        output = Path()
    return SyntheticBracketFixture(
        image=image,
        output_path=output,
        px_per_mm=px_per_mm,
        outer_size_mm=(60.0, 40.0),
        corner_radius_mm=5.0,
        hole_diameter_mm=4.2,
        slot_length_mm=15.0,
        slot_width_mm=5.0,
    )


def render_synthetic_calibration_photo(
    output_path: str | Path,
    *,
    paper_size: PaperSize = "a4",
    tilt_deg: float = 25.0,
    nominal_px_per_mm: float = 4.0,
    noise_sigma: float = 2.0,
    blur_kernel: int = 0,
    occlude_marker_id: int | None = None,
    seed: int = 1729,
) -> SyntheticCalibrationFixture:
    """Render a mat and representative part under repeatable perspective."""
    if not 0.0 <= tilt_deg <= 25.0:
        raise ValueError("tilt_deg must be between 0 and 25 degrees")
    if blur_kernel and (blur_kernel % 2 != 1 or blur_kernel < 3):
        raise ValueError("blur_kernel must be an odd integer of at least 3, or zero")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    width_mm, height_mm = PAPER_SIZES_MM[paper_size]
    width_px = round(width_mm * nominal_px_per_mm)
    height_px = round(height_mm * nominal_px_per_mm)
    mat = np.full((height_px, width_px, 3), 255, dtype=np.uint8)

    for marker_id in MARKER_IDS:
        left, top, marker_width, marker_height = marker_boxes_top_left(paper_size)[marker_id]
        x_px = round(left * nominal_px_per_mm)
        y_px = round(top * nominal_px_per_mm)
        size_x_px = round(marker_width * nominal_px_per_mm)
        size_y_px = round(marker_height * nominal_px_per_mm)
        cv2.rectangle(
            mat,
            (x_px, y_px),
            (x_px + size_x_px - 1, y_px + size_y_px - 1),
            (255, 255, 255),
            -1,
        )
        bits = marker_bit_image(marker_id)
        resized = cv2.resize(
            bits.astype(np.uint8) * 255,
            (size_x_px, size_y_px),
            interpolation=cv2.INTER_NEAREST,
        )
        mat[y_px : y_px + size_y_px, x_px : x_px + size_x_px] = cv2.merge(
            (255 - resized, 255 - resized, 255 - resized)
        )
        if occlude_marker_id == marker_id:
            cv2.rectangle(
                mat,
                (x_px - 5, y_px - 5),
                (x_px + size_x_px + 5, y_px + size_y_px + 5),
                (255, 255, 255),
                -1,
            )

    part_left_mm = width_mm / 2.0 - 30.0
    part_top_mm = height_mm / 2.0 - 20.0
    part_width_mm = 60.0
    part_height_mm = 40.0
    part_bbox_mm = (part_left_mm, part_top_mm, part_width_mm, part_height_mm)
    cv2.rectangle(
        mat,
        (
            round(part_left_mm * nominal_px_per_mm),
            round(part_top_mm * nominal_px_per_mm),
        ),
        (
            round((part_left_mm + part_width_mm) * nominal_px_per_mm),
            round((part_top_mm + part_height_mm) * nominal_px_per_mm),
        ),
        (45, 50, 55),
        -1,
    )
    cv2.circle(
        mat,
        (
            round((part_left_mm + 12.0) * nominal_px_per_mm),
            round((part_top_mm + 12.0) * nominal_px_per_mm),
        ),
        round(4.2 * nominal_px_per_mm / 2.0),
        (240, 240, 240),
        -1,
    )

    camera_distance_mm = 900.0
    tilt_radians = np.deg2rad(tilt_deg)
    source_corners = np.array(
        [[0.0, 0.0], [width_px, 0.0], [width_px, height_px], [0.0, height_px]],
        dtype=np.float32,
    )
    plane_points_mm = source_corners / nominal_px_per_mm
    plane_points_mm[:, 0] -= width_mm / 2.0
    plane_points_mm[:, 1] -= height_mm / 2.0
    projected = _project_tilted_plane(
        plane_points_mm,
        tilt_radians=tilt_radians,
        camera_distance_mm=camera_distance_mm,
    )
    x_min, y_min = projected.min(axis=0)
    x_max, y_max = projected.max(axis=0)
    projected_width_px = max(1.0, (x_max - x_min) * nominal_px_per_mm)
    projected_height_px = max(1.0, (y_max - y_min) * nominal_px_per_mm)
    destination = (projected - np.array([x_min, y_min])) * nominal_px_per_mm + np.array(
        [60.0, 60.0]
    )
    canvas_size = (
        int(np.ceil(projected_width_px + 120.0)),
        int(np.ceil(projected_height_px + 120.0)),
    )
    homography = cv2.getPerspectiveTransform(source_corners, destination.astype(np.float32))
    photo = cv2.warpPerspective(
        mat,
        homography,
        canvas_size,
        flags=cv2.INTER_CUBIC,
        borderValue=(220, 220, 220),
    )
    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, noise_sigma, photo.shape)
        photo = np.clip(photo.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    if blur_kernel:
        photo = cv2.GaussianBlur(photo, (blur_kernel, blur_kernel), 0)
    if not cv2.imwrite(str(output), photo):
        raise OSError(f"could not write synthetic fixture: {output}")
    return SyntheticCalibrationFixture(
        output_path=output,
        plane_size_mm=(width_mm, height_mm),
        nominal_px_per_mm=nominal_px_per_mm,
        tilt_deg=tilt_deg,
        photo_homography=homography,
        part_bbox_mm=part_bbox_mm,
    )


def _project_tilted_plane(
    points_mm: np.ndarray,
    *,
    tilt_radians: float,
    camera_distance_mm: float,
) -> np.ndarray:
    x_mm = points_mm[:, 0]
    y_mm = points_mm[:, 1]
    rotated_y = y_mm * np.cos(tilt_radians)
    rotated_z = y_mm * np.sin(tilt_radians)
    denominator = camera_distance_mm - rotated_z
    return np.column_stack(
        (
            camera_distance_mm * x_mm / denominator,
            camera_distance_mm * rotated_y / denominator,
        )
    )
