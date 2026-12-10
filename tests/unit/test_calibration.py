from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from oscar_vision.calibration.rectify import rectify_plane
from oscar_vision.errors import OscarError, OscarErrorCode
from oscar_vision.schemas import (
    IngestPhotoSetInput,
    PhotoInput,
)
from oscar_vision.server import ingest_photo_set
from tests.fixtures.synth_generator import render_synthetic_calibration_photo


@pytest.fixture
def tilted_photo(tmp_path: Path) -> Path:
    fixture = render_synthetic_calibration_photo(
        tmp_path / "tilted_25_deg.png",
        tilt_deg=25.0,
        noise_sigma=1.0,
        blur_kernel=3,
    )
    return fixture.output_path


def _rectify(path: Path, **kwargs):
    image = cv2.imread(str(path))
    assert image is not None
    return rectify_plane(
        image,
        method=kwargs.pop("method", "auto_aruco"),
        plane_size_mm=kwargs.pop("plane_size_mm", None),
        two_point_reference=kwargs.pop("two_point_reference", None),
        printer_scale_factor=kwargs.pop("printer_scale_factor", 1.0),
        part_height_mm=kwargs.pop("part_height_mm", None),
        camera_distance_mm=kwargs.pop("camera_distance_mm", None),
    )


def test_25_degree_tilt_reprojection_and_output_dimensions(tilted_photo: Path) -> None:
    result = _rectify(tilted_photo)

    width_px = result.calibrated_image.shape[1]
    measured_width_mm = width_px / result.px_per_mm

    assert result.reprojection_error_mm <= 0.15
    assert abs(measured_width_mm - result.plane_width_mm) < 1.0 / result.px_per_mm


def test_occluded_marker_returns_structured_marker_error(tmp_path: Path) -> None:
    fixture = render_synthetic_calibration_photo(
        tmp_path / "occluded.png",
        tilt_deg=12.0,
        noise_sigma=0.0,
        occlude_marker_id=2,
    )

    with pytest.raises(OscarError) as error:
        _rectify(fixture.output_path)

    assert error.value.code == OscarErrorCode.MARKERS_NOT_FOUND
    assert error.value.details["detected_ids"] == [0, 1, 3]


def test_part_height_over_10_mm_without_distance_warns(tilted_photo: Path) -> None:
    result = _rectify(tilted_photo, part_height_mm=12.0)

    assert "PARALLAX_WARNING" in result.warnings


def test_ingest_registers_normalized_asset_and_compact_png_preview(
    tilted_photo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))

    result = ingest_photo_set(
        IngestPhotoSetInput(
            session_id="ingest-session",
            photos=[PhotoInput(view="top", path=str(tilted_photo))],
        )
    )

    assert result.structuredContent is not None
    photo = result.structuredContent["result"]["photos"][0]
    assert Path(photo["asset"]["path"]).is_file()
    assert Path(photo["preview_path"]).is_file()
    preview = cv2.imread(photo["preview_path"])
    assert preview is not None
    assert max(preview.shape[:2]) <= 1024
    assert any(content.type == "image" for content in result.content)


def test_ingest_applies_exif_orientation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    pixels = np.zeros((40, 80, 3), dtype=np.uint8)
    pixels[:, ::8] = 255
    image = Image.fromarray(pixels)
    exif = Image.Exif()
    exif[274] = 6
    source_path = tmp_path / "oriented.jpg"
    image.save(source_path, exif=exif)

    result = ingest_photo_set(
        IngestPhotoSetInput(
            session_id="orientation-session",
            photos=[PhotoInput(view="top", path=str(source_path))],
        )
    )

    assert result.structuredContent is not None
    photo = result.structuredContent["result"]["photos"][0]
    assert (photo["width_px"], photo["height_px"]) == (40, 80)


def test_ingest_extracts_camera_make_model_lens_and_focal_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    source_path = tmp_path / "camera.jpg"
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)
    pixels[:, ::8] = 255
    pixels[::8, :] = 200
    image = Image.fromarray(pixels)
    exif = Image.Exif()
    exif[271] = "ExampleCamera"
    exif[272] = "Model 1"
    exif[42035] = "ExampleLens"
    exif[42036] = "Prime 50"
    exif[37386] = (50, 1)
    exif[41989] = 75
    exif[274] = 1
    image.save(source_path, exif=exif)

    result = ingest_photo_set(
        IngestPhotoSetInput(
            session_id="camera-exif-session",
            photos=[PhotoInput(view="top", path=str(source_path))],
        )
    )

    assert result.structuredContent is not None
    camera = result.structuredContent["result"]["photos"][0]["camera_metadata"]
    assert camera["make"] == "ExampleCamera"
    assert camera["model"] == "Model 1"
    assert camera["lens_model"] == "Prime 50"
    assert camera["focal_length_mm"] == 50.0
    assert camera["focal_length_35mm_mm"] == 75.0


def test_four_point_cutting_mat_calibration_rectifies_known_plane() -> None:
    plane_width_mm = 210.0
    plane_height_mm = 297.0
    source = np.full((600, 600, 3), 255, dtype=np.uint8)
    corners = (
        (150.0, 100.0),
        (500.0, 130.0),
        (470.0, 520.0),
        (120.0, 480.0),
    )
    cv2.polylines(source, [np.asarray(corners, dtype=np.int32)], True, (0, 0, 0), 3)

    result = rectify_plane(
        source,
        method="four_points",
        plane_size_mm=(plane_width_mm, plane_height_mm),
        two_point_reference=None,
        four_point_reference=corners,
        printer_scale_factor=1.0,
    )

    assert abs(result.plane_width_mm - plane_width_mm) < 1e-9
    assert abs(result.plane_height_mm - plane_height_mm) < 1e-9
    assert result.reprojection_error_mm <= 0.15
    assert result.calibrated_image.shape[1] == round(plane_width_mm * result.px_per_mm)
