from pathlib import Path

import cv2
import numpy as np
import pytest

from oscar_vision.diff.cad_compare import compare_cad_images
from oscar_vision.extraction.segment import segment_part
from oscar_vision.schemas import (
    AnsweredQuestion,
    CalibratedAssetMetadata,
    CanonicalPartSpec,
    CompareCadToPhotoInput,
    ErrorPayload,
    HoleFeature,
    HoleSemanticsUpdate,
    InspectFeatureCropInput,
    OpenQuestion,
    PartOverride,
    PointMM,
    UpdatePartContextInput,
)
from oscar_vision.server import compare_cad_to_photo, inspect_feature_crop, update_part_context
from oscar_vision.store.session import SessionStore
from tests.fixtures.synth_generator import render_synthetic_bracket


def test_feature_crop_preserves_full_resolution_and_mm_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    fixture = render_synthetic_bracket(tmp_path / "bracket.png")
    mask = segment_part(fixture.image, polarity="auto").mask
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    assert hierarchy is not None
    hole_contour = next(
        contour
        for contour, node in zip(contours, hierarchy[0], strict=True)
        if node[3] >= 0
    )
    center, radius = cv2.minEnclosingCircle(hole_contour)
    center_mm = (
        float(center[0] / fixture.px_per_mm),
        float((fixture.image.shape[0] - 1 - center[1]) / fixture.px_per_mm),
    )
    diameter_mm = (2.0 * float(radius) - 1.0) / fixture.px_per_mm
    spec = CanonicalPartSpec(
        source_session_id="crop-session",
        holes=[
            HoleFeature(
                feature_id="H1",
                center_mm=PointMM(x=center_mm[0], y=center_mm[1]),
                raw_mm=diameter_mm,
                snapped_mm=diameter_mm,
                confidence=0.99,
            )
        ],
    )
    store = SessionStore("crop-session")
    calibrated = store.register_asset(fixture.output_path, role="calibrated_plane")
    store.set_calibrated_asset_metadata(
        CalibratedAssetMetadata(
            calibrated_asset_id=calibrated.asset_id,
            px_per_mm=fixture.px_per_mm,
            plane_size_mm={"width": 90.0, "height": 70.0},
        )
    )
    store.set_latest_spec(spec)

    result = inspect_feature_crop(
        InspectFeatureCropInput(
            session_id=store.session_id,
            calibrated_asset_id=calibrated.asset_id,
            feature_id="H1",
            padding_mm=3.0,
            grid_step_mm=1.0,
        )
    )

    assert result.structuredContent is not None
    payload = result.structuredContent["result"]
    crop = cv2.imread(payload["crop_path"], cv2.IMREAD_COLOR)
    assert crop is not None
    expected_width_mm = diameter_mm + 6.0
    expected_height_mm = diameter_mm + 6.0
    assert abs(payload["bbox_mm"]["width"] - expected_width_mm) <= 1.0 / fixture.px_per_mm
    assert abs(payload["bbox_mm"]["height"] - expected_height_mm) <= 1.0 / fixture.px_per_mm
    assert abs(crop.shape[1] - expected_width_mm * fixture.px_per_mm) <= 1
    assert abs(crop.shape[0] - expected_height_mm * fixture.px_per_mm) <= 1


def test_engineer_overrides_take_precedence_after_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    store = SessionStore("override-session", cache_dir=tmp_path / "cache")
    store.set_latest_spec(
        CanonicalPartSpec(
            holes=[
                HoleFeature(
                    feature_id="H1",
                    center_mm=PointMM(x=10.0, y=10.0),
                    raw_mm=4.17,
                    snapped_mm=4.2,
                    confidence=0.95,
                ),
                HoleFeature(
                    feature_id="H2",
                    center_mm=PointMM(x=20.0, y=10.0),
                    raw_mm=5.9,
                    snapped_mm=5.9,
                    confidence=0.95,
                ),
            ],
            open_questions_for_engineer=[
                OpenQuestion(
                    question_id="Q_custom",
                    question="Confirm the manufacturing process.",
                )
            ],
        )
    )
    result = update_part_context(
        UpdatePartContextInput(
            session_id=store.session_id,
            overrides=[
                PartOverride(
                    override_id="caliper-h1",
                    target_feature_id="H1",
                    property_path="diameter_mm",
                    value=4.25,
                    unit="mm",
                )
            ],
            thickness_z_mm=3.0,
            hole_semantics=[
                HoleSemanticsUpdate(
                    feature_id="H1",
                    semantic_type="blind",
                    depth_mm=2.1,
                )
            ],
            answered_questions=[
                AnsweredQuestion(question_id="Q_H2_semantics", answer="through")
            ],
        )
    )

    assert result.spec is not None
    assert result.spec.holes[0].raw_mm == 4.17
    assert result.spec.holes[0].snapped_mm == 4.25
    assert result.spec.holes[0].semantic_type == "blind"
    assert result.spec.holes[0].depth_mm is not None
    assert result.spec.holes[0].depth_mm.raw_mm == 2.1
    assert [
        question.question_id for question in result.spec.open_questions_for_engineer
    ] == ["Q_custom"]
    assert any(
        parameter.source_feature_id == "H1"
        and parameter.reason == "Engineer-confirmed semantic type: blind."
        for parameter in result.spec.suggested_varset
    )
    assert any(
        parameter.name == "thickness_z_mm" and parameter.value == 3.0
        for parameter in result.spec.suggested_varset
    )

    reloaded = SessionStore.load(store.session_id, cache_dir=tmp_path / "cache")
    assert reloaded.context.latest_spec == result.spec
    second = update_part_context(
        UpdatePartContextInput(session_id=store.session_id)
    )
    assert second.spec == result.spec


def test_identical_cad_wireframe_matches_photo(
    tmp_path: Path,
) -> None:
    fixture = render_synthetic_bracket(tmp_path / "photo.png")
    mask = segment_part(fixture.image, polarity="auto").mask
    cad = _wireframe(mask)

    result = compare_cad_images(
        fixture.image,
        cad,
        px_per_mm=fixture.px_per_mm,
        threshold_mm=0.30,
    )

    assert result.iou >= 0.98
    assert result.max_contour_error_mm <= 0.30
    assert result.mean_contour_error_mm <= 0.15
    assert result.passed


@pytest.mark.parametrize(
    ("defect", "expected_point_mm"),
    [
        ("hole_shift", (27.0, 45.0)),
        ("wall_error", (75.0, 35.0)),
    ],
)
def test_defects_fail_and_localize(
    tmp_path: Path,
    defect: str,
    expected_point_mm: tuple[float, float],
) -> None:
    fixture = render_synthetic_bracket(tmp_path / f"{defect}_photo.png")
    mask = segment_part(fixture.image, polarity="auto").mask
    defective_mask = mask.copy()
    if defect == "hole_shift":
        center_x = round(25.0 * fixture.px_per_mm)
        center_y = round(25.0 * fixture.px_per_mm)
        radius_px = round(2.1 * fixture.px_per_mm)
        cv2.circle(defective_mask, (center_x, center_y), radius_px, 255, -1)
        shifted_center = (center_x + round(2.0 * fixture.px_per_mm), center_y)
        cv2.circle(defective_mask, shifted_center, radius_px, 0, -1)
    else:
        right_edge = round(75.0 * fixture.px_per_mm)
        top = round(20.0 * fixture.px_per_mm)
        bottom = round(50.0 * fixture.px_per_mm)
        cv2.rectangle(
            defective_mask,
            (right_edge, top),
            (right_edge + round(1.5 * fixture.px_per_mm), bottom),
            255,
            -1,
        )
    cad = _wireframe(defective_mask)

    result = compare_cad_images(
        fixture.image,
        cad,
        px_per_mm=fixture.px_per_mm,
        threshold_mm=0.30,
        max_translation_mm=0.0,
    )

    assert result.max_contour_error_mm > 0.30
    assert not result.passed
    localization_error = float(
        np.linalg.norm(np.asarray(result.worst_deviation_point_mm) - expected_point_mm)
    )
    assert localization_error <= 1.0


def test_compare_rejects_mismatched_capture_projection(
    tmp_path: Path,
) -> None:
    fixture = render_synthetic_bracket(tmp_path / "projection-photo.png")
    mask = segment_part(fixture.image, polarity="auto").mask
    cad = _wireframe(mask)[: mask.shape[0] // 2, :]

    with pytest.raises(ValueError, match="aspect ratio"):
        compare_cad_images(
            fixture.image,
            cad,
            px_per_mm=fixture.px_per_mm,
            threshold_mm=0.30,
        )


def test_compare_tool_requires_png_walter_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    fixture = render_synthetic_bracket(tmp_path / "png-check-photo.png")
    store = SessionStore("png-check-session")
    calibrated = store.register_asset(fixture.output_path, role="calibrated_plane")
    store.set_calibrated_asset_metadata(
        CalibratedAssetMetadata(
            calibrated_asset_id=calibrated.asset_id,
            px_per_mm=fixture.px_per_mm,
            plane_size_mm={"width": 90.0, "height": 70.0},
        )
    )
    non_png_path = tmp_path / "wireframe.jpg"
    cv2.imwrite(str(non_png_path), fixture.image)

    result = compare_cad_to_photo(
        CompareCadToPhotoInput(
            session_id=store.session_id,
            calibrated_asset_id=calibrated.asset_id,
            cad_render_path=str(non_png_path),
        )
    )

    assert isinstance(result, ErrorPayload)
    assert "PNG" in result.message


def test_compare_tool_requires_absolute_walter_capture_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    fixture = render_synthetic_bracket(tmp_path / "absolute-path-photo.png")
    store = SessionStore("absolute-path-session")
    calibrated = store.register_asset(fixture.output_path, role="calibrated_plane")
    store.set_calibrated_asset_metadata(
        CalibratedAssetMetadata(
            calibrated_asset_id=calibrated.asset_id,
            px_per_mm=fixture.px_per_mm,
            plane_size_mm={"width": 90.0, "height": 70.0},
        )
    )

    result = compare_cad_to_photo(
        CompareCadToPhotoInput(
            session_id=store.session_id,
            calibrated_asset_id=calibrated.asset_id,
            cad_render_path="wireframe.png",
        )
    )

    assert isinstance(result, ErrorPayload)
    assert "absolute" in result.message


def _wireframe(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    canvas = np.full((*mask.shape, 3), 255, dtype=np.uint8)
    cv2.drawContours(canvas, contours, -1, (0, 0, 0), 1, cv2.LINE_8)
    return canvas
