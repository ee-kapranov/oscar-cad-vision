from pathlib import Path

import cv2
import numpy as np
from mcp.types import CallToolResult

from oscar_vision.errors import OscarErrorCode
from oscar_vision.extraction.segment import segment_part
from oscar_vision.schemas import (
    CalibratePlaneInput,
    CompareCadToPhotoInput,
    ErrorPayload,
    ExtractPartFeaturesInput,
    HoleSemanticsUpdate,
    IngestPhotoSetInput,
    InspectFeatureCropInput,
    PartOverride,
    PhotoInput,
    UpdatePartContextInput,
)
from oscar_vision.server import (
    calibrate_plane,
    compare_cad_to_photo,
    extract_part_features,
    ingest_photo_set,
    inspect_feature_crop,
    update_part_context,
)
from tests.fixtures.synth_generator import render_synthetic_calibration_photo


def test_complete_photo_to_cad_diff_pipeline(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("OSCAR_CACHE_DIR", str(tmp_path / "cache"))
    fixture = render_synthetic_calibration_photo(
        tmp_path / "tilted_20_deg.png",
        tilt_deg=20.0,
        noise_sigma=0.5,
    )

    ingested_result = ingest_photo_set(
        IngestPhotoSetInput(
            session_id="photo-to-diff-e2e",
            photos=[PhotoInput(view="top", path=str(fixture.output_path))],
        )
    )
    ingested = _result_payload(ingested_result)
    session_id = ingested["session_id"]
    source_asset_id = ingested["photos"][0]["asset"]["asset_id"]

    calibrated_result = calibrate_plane(
        CalibratePlaneInput(
            session_id=session_id,
            source_asset_id=source_asset_id,
            method="auto_aruco",
            plane_size_mm={
                "width": fixture.plane_size_mm[0],
                "height": fixture.plane_size_mm[1],
            },
        )
    )
    calibrated = _result_payload(calibrated_result)
    assert calibrated["reprojection_error_mm"] <= 0.15
    calibrated_asset_id = calibrated["calibrated_asset_id"]

    extracted_result = extract_part_features(
        ExtractPartFeaturesInput(
            session_id=session_id,
            calibrated_asset_id=calibrated_asset_id,
            standard_snap="metric_cnc",
            part_polarity="dark_on_light",
        )
    )
    extracted = _result_payload(extracted_result)
    spec = extracted["spec"]
    assert spec["holes"]
    hole = spec["holes"][0]

    inspected_result = inspect_feature_crop(
        InspectFeatureCropInput(
            session_id=session_id,
            calibrated_asset_id=calibrated_asset_id,
            feature_id=hole["feature_id"],
            padding_mm=3.0,
            grid_step_mm=1.0,
        )
    )
    inspected = _result_payload(inspected_result)
    assert Path(inspected["crop_path"]).is_file()

    updated_result = update_part_context(
        UpdatePartContextInput(
            session_id=session_id,
            overrides=[
                PartOverride(
                    override_id="e2e-caliper-override",
                    target_feature_id=hole["feature_id"],
                    property_path="diameter_mm",
                    value=4.2,
                    unit="mm",
                )
            ],
            thickness_z_mm=3.0,
            hole_semantics=[
                HoleSemanticsUpdate(
                    feature_id=hole["feature_id"],
                    semantic_type="through",
                )
            ],
        )
    )
    assert not isinstance(updated_result, ErrorPayload)
    assert updated_result.spec is not None
    updated_hole = updated_result.spec.holes[0]
    assert updated_hole.raw_mm == hole["raw_mm"]
    assert updated_hole.snapped_mm == 4.2
    assert updated_hole.semantic_type == "through"

    calibrated_path = Path(calibrated["calibrated_image_path"])
    calibrated_image = cv2.imread(str(calibrated_path), cv2.IMREAD_COLOR)
    assert calibrated_image is not None
    mask = segment_part(calibrated_image, polarity="dark_on_light").mask
    cad_path = tmp_path / "simulated_cad_wireframe.png"
    cv2.imwrite(str(cad_path), _wireframe(mask))

    comparison_result = compare_cad_to_photo(
        CompareCadToPhotoInput(
            session_id=session_id,
            calibrated_asset_id=calibrated_asset_id,
            cad_render_path=str(cad_path),
            threshold_mm=0.30,
            max_rotation_deg=0.0,
            max_translation_mm=0.0,
        )
    )
    comparison = _result_payload(comparison_result)
    assert comparison["iou"] >= 0.98
    assert comparison["max_contour_error_mm"] <= 0.30
    assert comparison["passed"] is True
    assert Path(comparison["overlay_path"]).is_file()


def _result_payload(result: CallToolResult | ErrorPayload) -> dict:
    assert not isinstance(result, ErrorPayload), (
        result.error_code
        if isinstance(result, ErrorPayload)
        else OscarErrorCode.NOT_IMPLEMENTED
    )
    assert result.structuredContent is not None
    return result.structuredContent["result"]


def _wireframe(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    canvas = np.full((*mask.shape, 3), 255, dtype=np.uint8)
    cv2.drawContours(canvas, contours, -1, (0, 0, 0), 1, cv2.LINE_8)
    return canvas
