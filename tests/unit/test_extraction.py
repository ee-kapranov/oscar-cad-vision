from pathlib import Path

import cv2
import numpy as np
import pytest

from oscar_vision.errors import OscarErrorCode
from oscar_vision.extraction.contour_fit import fit_outer_contour
from oscar_vision.extraction.holes import classify_inner_contours, detect_symmetry_axes
from oscar_vision.extraction.segment import AmbiguousSegmentationError, segment_part
from oscar_vision.extraction.standard_snap import snap_part_spec
from oscar_vision.schemas import (
    CalibratedAssetMetadata,
    CanonicalPartSpec,
    ErrorPayload,
    ExtractPartFeaturesInput,
)
from oscar_vision.server import extract_part_features
from oscar_vision.store.session import SessionStore
from tests.fixtures.synth_generator import render_synthetic_bracket


def test_extracts_synthetic_bracket_with_required_accuracy(tmp_path: Path) -> None:
    fixture = render_synthetic_bracket(tmp_path / "bracket.png")
    segmentation = segment_part(fixture.image, polarity="auto")
    outline = fit_outer_contour(
        segmentation.outer_contour,
        image_height_px=fixture.image.shape[0],
        px_per_mm=fixture.px_per_mm,
    )
    holes, slots = classify_inner_contours(
        segmentation.mask,
        image_height_px=fixture.image.shape[0],
        px_per_mm=fixture.px_per_mm,
    )
    axes = detect_symmetry_axes(
        segmentation.mask,
        image_height_px=fixture.image.shape[0],
        px_per_mm=fixture.px_per_mm,
    )
    spec = snap_part_spec(
        CanonicalPartSpec(outline=outline, holes=holes, slots=slots, symmetry_axes=axes),
        profile="metric_cnc",
    )

    outline_points = [
        point for feature in spec.outline for point in (feature.start_mm, feature.end_mm)
    ]
    measured_dimensions = [
        max(point.x for point in outline_points) - min(point.x for point in outline_points),
        max(point.y for point in outline_points) - min(point.y for point in outline_points),
    ]
    measured_dimensions.extend(
        feature.snapped_mm or feature.raw_mm
        for feature in spec.outline
        if feature.type == "arc"
    )
    measured_dimensions.extend(hole.snapped_mm or hole.raw_mm for hole in spec.holes)
    measured_dimensions.extend(
        (slot.length.snapped_mm or slot.length.raw_mm) for slot in spec.slots
    )
    measured_dimensions.extend(
        (slot.width.snapped_mm or slot.width.raw_mm) for slot in spec.slots
    )
    expected_dimensions = [60.0, 40.0, 5.0, 5.0, 5.0, 5.0]
    expected_dimensions.extend([4.2] * 4)
    expected_dimensions.extend([15.0, 5.0])
    max_error = max(
        abs(actual - expected)
        for actual, expected in zip(
            sorted(measured_dimensions), sorted(expected_dimensions), strict=True
        )
    )

    assert max_error <= 0.25
    assert len(spec.holes) == 4
    assert len(spec.slots) == 1
    assert all(hole.semantic_type == "unknown" for hole in spec.holes)
    assert spec.suggested_varset
    assert len(spec.symmetry_axes) == 2


def test_low_contrast_input_returns_ambiguous_with_diagnostic_mask() -> None:
    background = np.full((280, 360, 3), 201, dtype=np.uint8)
    cv2.rectangle(background, (60, 70), (300, 230), (194, 194, 194), -1)

    with pytest.raises(AmbiguousSegmentationError) as error:
        segment_part(background, polarity="dark_on_light")

    assert error.value.code == OscarErrorCode.CONTOUR_EXTRACTION_AMBIGUOUS
    assert error.value.diagnostic_mask.dtype == np.uint8
    assert error.value.diagnostic_mask.shape == background.shape


def test_server_persists_extraction_assets_and_latest_spec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    fixture = render_synthetic_bracket(tmp_path / "bracket.png")
    store = SessionStore("extraction-server")
    calibrated_asset = store.register_asset(
        fixture.output_path,
        role="calibrated_plane",
        media_type="image/png",
    )
    store.set_calibrated_asset_metadata(
        CalibratedAssetMetadata(
            calibrated_asset_id=calibrated_asset.asset_id,
            px_per_mm=fixture.px_per_mm,
            plane_size_mm={"width": 90.0, "height": 70.0},
        )
    )

    result = extract_part_features(
        ExtractPartFeaturesInput(
            session_id=store.session_id,
            calibrated_asset_id=calibrated_asset.asset_id,
        )
    )

    assert result.structuredContent is not None
    payload = result.structuredContent["result"]
    assert Path(payload["overlay_path"]).is_file()
    reloaded = SessionStore.load(store.session_id)
    assert Path(reloaded.get_asset(payload["mask_asset_id"]).path).is_file()
    assert any(content.type == "image" for content in result.content)
    assert reloaded.context.latest_spec is not None


def test_server_registers_ambiguity_diagnostic_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    source_path = tmp_path / "low_contrast.png"
    source = np.full((280, 360, 3), 201, dtype=np.uint8)
    cv2.rectangle(source, (60, 70), (300, 230), (194, 194, 194), -1)
    assert cv2.imwrite(str(source_path), source)
    store = SessionStore("ambiguous-server")
    calibrated_asset = store.register_asset(source_path, role="calibrated_plane")
    store.set_calibrated_asset_metadata(
        CalibratedAssetMetadata(
            calibrated_asset_id=calibrated_asset.asset_id,
            px_per_mm=4.0,
            plane_size_mm={"width": 90.0, "height": 70.0},
        )
    )

    result = extract_part_features(
        ExtractPartFeaturesInput(
            session_id=store.session_id,
            calibrated_asset_id=calibrated_asset.asset_id,
            part_polarity="dark_on_light",
        )
    )

    assert isinstance(result, ErrorPayload)
    assert result.error_code == OscarErrorCode.CONTOUR_EXTRACTION_AMBIGUOUS
    diagnostic_id = result.details["diagnostic_mask_asset_id"]
    assert isinstance(diagnostic_id, str)
    assert Path(SessionStore.load(store.session_id).get_asset(diagnostic_id).path).is_file()
