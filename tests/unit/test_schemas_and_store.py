import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from oscar_vision.schemas import (
    AssetReference,
    CalibratePlaneInput,
    CanonicalPartSpec,
    CompareCadToPhotoInput,
    DistortionProfile,
    ErrorPayload,
    ExtractPartFeaturesInput,
    GenerateCalibrationMatInput,
    HoleFeature,
    IngestPhotoSetInput,
    InspectFeatureCropInput,
    MeasuredMM,
    OutlineLineSegment,
    PartContext,
    PartOverride,
    PointMM,
    UpdatePartContextInput,
)
from oscar_vision.server import mcp
from oscar_vision.store import session as session_module
from oscar_vision.store.cache_gc import cleanup_cache, cleanup_expired_sessions
from oscar_vision.store.session import SessionStore


def _sample_spec() -> CanonicalPartSpec:
    return CanonicalPartSpec(
        source_session_id="sample-session",
        calibrated_asset_id="calibrated",
        outline=[
            OutlineLineSegment(
                type="line",
                feature_id="E1",
                start_mm=PointMM(x=0.0, y=0.0),
                end_mm=PointMM(x=60.0, y=0.0),
                raw_mm=59.97,
                snapped_mm=60.0,
                confidence=0.99,
                fit_error_max_mm=0.04,
            )
        ],
        holes=[
            HoleFeature(
                feature_id="H1",
                center_mm=PointMM(x=5.0, y=5.0),
                raw_mm=4.23,
                snapped_mm=4.2,
                confidence=0.98,
            )
        ],
    )


def test_strict_schemas_reject_unknown_top_level_and_nested_fields() -> None:
    with pytest.raises(ValidationError):
        PartContext(session_id="session", unexpected=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        HoleFeature(
            feature_id="H1",
            center_mm={"x": 0.0, "y": 0.0, "z": 0.0},
            raw_mm=4.0,
            snapped_mm=4.0,
            confidence=1.0,
        )


def test_canonical_spec_json_round_trip_preserves_raw_and_snapped_measurements() -> None:
    spec = _sample_spec()

    restored = CanonicalPartSpec.model_validate_json(spec.model_dump_json())

    assert restored == spec
    assert restored.outline[0].raw_mm == 59.97
    assert restored.outline[0].snapped_mm == 60.0
    assert restored.holes[0].depth_mm is None


def test_session_and_asset_index_reload_across_restart(tmp_path: Path) -> None:
    image_path = tmp_path / "part.png"
    image_path.write_bytes(b"synthetic png bytes")
    store = SessionStore(session_id="reload-session", cache_dir=tmp_path / "cache")
    asset = store.register_asset(image_path, role="source_photo", media_type="image/png")
    override = PartOverride(
        override_id="override-1",
        target_feature_id="H1",
        property_path="diameter_mm",
        value=4.2,
        unit="mm",
    )
    store.context.overrides.append(override)
    store.context.latest_spec = _sample_spec()
    store.save_context()

    restarted = SessionStore.load("reload-session", cache_dir=tmp_path / "cache")

    assert restarted.context == store.context
    assert restarted.get_asset(asset.asset_id).sha256 == asset.asset_id
    assert restarted.get_asset(asset.asset_id).path == asset.path
    assert restarted.context.overrides[0].value == 4.2
    assert restarted.context.latest_spec == _sample_spec()


def test_context_save_uses_same_directory_atomic_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(session_id="atomic-session", cache_dir=tmp_path / "cache")
    replacements: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def record_replace(source: str | bytes | os.PathLike, destination: str | bytes | os.PathLike):
        source_path = Path(source)
        destination_path = Path(destination)
        replacements.append((source_path, destination_path))
        assert source_path.parent == destination_path.parent
        assert source_path.is_file()
        real_replace(source, destination)

    monkeypatch.setattr(session_module.os, "replace", record_replace)

    store.save_context()

    assert replacements == [(replacements[0][0], store.context_path)]
    assert not replacements[0][0].exists()
    assert PartContext.model_validate_json(store.context_path.read_text()) == store.context


def test_asset_map_requires_matching_asset_id() -> None:
    now = datetime.now(UTC)
    asset = AssetReference(
        asset_id="a" * 64,
        path="/tmp/a.png",
        sha256="a" * 64,
        media_type="image/png",
        byte_size=1,
        role="source_photo",
        created_at=now,
    )

    with pytest.raises(ValidationError):
        PartContext(session_id="session", assets={"different": asset})


def test_distortion_profile_round_trip(tmp_path: Path) -> None:
    store = SessionStore(session_id="lens-session", cache_dir=tmp_path / "cache")
    profile = DistortionProfile(
        profile_id="example-model-50mm",
        camera_make="ExampleCamera",
        camera_model="Model 1",
        lens_model="Prime 50",
        focal_length_mm=50.0,
        coefficients=[-0.1, 0.02, 0.0, 0.0, 0.0],
        source="calibration",
        confidence=0.95,
    )

    store.set_distortion_profile(profile)
    restarted = SessionStore.load("lens-session", cache_dir=tmp_path / "cache")

    assert restarted.get_distortion_profile(profile.profile_id) == profile
    assert restarted.list_distortion_profiles() == [profile]


def test_cache_cleanup_removes_only_expired_sessions(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    old_store = SessionStore(session_id="old-session", cache_dir=root)
    new_store = SessionStore(session_id="new-session", cache_dir=root)
    now = datetime.now(UTC)
    old_time = (now - timedelta(hours=49)).timestamp()
    new_time = (now - timedelta(minutes=5)).timestamp()
    for path in old_store.session_dir.rglob("*"):
        if path.is_file():
            os.utime(path, (old_time, old_time))
    os.utime(old_store.session_dir, (old_time, old_time))
    for path in new_store.session_dir.rglob("*"):
        if path.is_file():
            os.utime(path, (new_time, new_time))
    os.utime(new_store.session_dir, (new_time, new_time))

    result = cleanup_expired_sessions(root, ttl=timedelta(hours=48), now=now)
    convenience_result = cleanup_cache(root, ttl_hours=1, now=now)

    assert result.removed_session_ids == ["old-session"]
    assert result.retained_session_ids == ["new-session"]
    assert not old_store.session_dir.exists()
    assert new_store.session_dir.exists()
    assert convenience_result.retained_session_ids == ["new-session"]


@pytest.mark.parametrize(
    ("tool_name", "input_payload"),
    [
        (
            "inspect_feature_crop",
            InspectFeatureCropInput(
                session_id="session",
                calibrated_asset_id="asset",
                feature_id="E1",
            ),
        ),
        ("update_part_context", UpdatePartContextInput(session_id="session")),
        (
            "compare_cad_to_photo",
            CompareCadToPhotoInput(
                session_id="session",
                calibrated_asset_id="asset",
                cad_render_path="/tmp/cad.png",
            ),
        ),
    ],
)
def test_all_mcp_tools_are_strict_registered(
    tool_name: str, input_payload: object
) -> None:
    tool = mcp._tool_manager.get_tool(tool_name)  # noqa: SLF001
    assert tool is not None
    assert tool.parameters["additionalProperties"] is False
    request_reference = tool.parameters["properties"]["request"]["$ref"]
    request_definition_name = request_reference.rsplit("/", 1)[-1]
    assert tool.parameters["$defs"][request_definition_name]["additionalProperties"] is False

    with pytest.raises(ValidationError):
        tool.fn_metadata.arg_model.model_validate(
            {"request": input_payload, "unexpected": True}
        )

@pytest.mark.parametrize(
    ("tool_name", "input_type"),
    [
        ("extract_part_features", ExtractPartFeaturesInput),
        ("generate_calibration_mat", GenerateCalibrationMatInput),
        ("ingest_photo_set", IngestPhotoSetInput),
        ("calibrate_plane", CalibratePlaneInput),
    ],
)
def test_sprint1_mcp_tools_are_strict_registered(tool_name: str, input_type: type) -> None:
    tool = mcp._tool_manager.get_tool(tool_name)  # noqa: SLF001
    assert tool is not None
    assert tool.parameters["additionalProperties"] is False
    request_reference = tool.parameters["properties"]["request"]["$ref"]
    request_definition_name = request_reference.rsplit("/", 1)[-1]
    assert tool.parameters["$defs"][request_definition_name]["additionalProperties"] is False
    assert input_type.model_json_schema()["additionalProperties"] is False


def test_all_strict_models_forbid_extra_json_schema_properties() -> None:
    model_types = [
        CanonicalPartSpec,
        PartContext,
        ErrorPayload,
        GenerateCalibrationMatInput,
        MeasuredMM,
    ]
    for model_type in model_types:
        assert model_type.model_json_schema()["additionalProperties"] is False
