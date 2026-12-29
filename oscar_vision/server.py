"""FastMCP server entry point for O.S.C.A.R."""

from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import CallToolResult, TextContent
from PIL import Image as PillowImage
from PIL import ImageOps
from pydantic import JsonValue

from oscar_vision.calibration.aruco_mat import generate_aruco_mat
from oscar_vision.calibration.camera import extract_camera_metadata, merge_camera_metadata
from oscar_vision.calibration.rectify import rectify_plane
from oscar_vision.diff.cad_compare import compare_cad_images
from oscar_vision.diff.render_compare import compare_render_pair, inspect_single_render
from oscar_vision.errors import OscarError, OscarErrorCode
from oscar_vision.extraction.contour_fit import fit_outer_contour
from oscar_vision.extraction.holes import classify_inner_contours, detect_symmetry_axes
from oscar_vision.extraction.segment import AmbiguousSegmentationError, segment_part
from oscar_vision.extraction.sketch import analyze_sketch
from oscar_vision.extraction.standard_snap import recompute_part_spec, snap_part_spec
from oscar_vision.schemas import (
    AnalyzeModelRendersInput,
    AnalyzeModelRendersOutput,
    AnalyzeSketchImageInput,
    AnalyzeSketchImageOutput,
    BBoxPx,
    CalibratedAssetMetadata,
    CalibratePlaneInput,
    CalibratePlaneOutput,
    CameraMetadata,
    CanonicalPartSpec,
    ChangedRegion,
    CompareCadToPhotoInput,
    CompareCadToPhotoOutput,
    DimensionCropRef,
    ErrorPayload,
    ExtractPartFeaturesInput,
    ExtractPartFeaturesOutput,
    GenerateCalibrationMatInput,
    GenerateCalibrationMatOutput,
    HoleSemanticsUpdate,
    IngestedPhoto,
    IngestPhotoSetInput,
    IngestPhotoSetOutput,
    InspectFeatureCropInput,
    InspectFeatureCropOutput,
    ListDistortionProfilesInput,
    ListDistortionProfilesOutput,
    MeasuredMM,
    NormalizedBBox,
    PartOverride,
    RegisterDistortionProfileInput,
    RegisterDistortionProfileOutput,
    RenderDiffSummary,
    RenderMetrics,
    SketchHoleHint,
    SuggestedParameter,
    UpdatePartContextInput,
    UpdatePartContextOutput,
)
from oscar_vision.store.session import SessionStore
from oscar_vision.vision.cropper import render_feature_crop
from oscar_vision.vision.overlay import render_feature_overlay

mcp = FastMCP("oscar-cad-vision")
_BLUR_THRESHOLD = 35.0
_PREVIEW_MAX_DIMENSION_PX = 1024
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _not_implemented(tool_name: str) -> ErrorPayload:
    error = OscarError(
        code=OscarErrorCode.NOT_IMPLEMENTED,
        message=f"{tool_name} is not implemented in the Sprint 0 scaffold.",
        details={"tool": tool_name, "sprint": 0},
        hint="This tool is intentionally pending a later O.S.C.A.R. sprint.",
    )
    return ErrorPayload.model_validate(error.to_dict())


def _normalize_photo(
    source_path: Path,
) -> tuple[PillowImage.Image, PillowImage.Image, float, CameraMetadata | None]:
    with PillowImage.open(source_path) as source:
        normalized = ImageOps.exif_transpose(source).convert("RGB")
        normalized.load()
    camera_metadata = extract_camera_metadata(source_path)
    gray = cv2.cvtColor(np.asarray(normalized), cv2.COLOR_RGB2GRAY)
    height_px, width_px = gray.shape
    normalization_scale = 1024.0 / max(width_px, height_px)
    normalized_size = (
        max(1, round(width_px * normalization_scale)),
        max(1, round(height_px * normalization_scale)),
    )
    if normalized_size != (width_px, height_px):
        sharpness_gray = cv2.resize(gray, normalized_size, interpolation=cv2.INTER_AREA)
    else:
        sharpness_gray = gray
    sharpness_score = float(cv2.Laplacian(sharpness_gray, cv2.CV_64F).var())
    preview = normalized.copy()
    preview.thumbnail(
        (_PREVIEW_MAX_DIMENSION_PX, _PREVIEW_MAX_DIMENSION_PX),
        resample=PillowImage.Resampling.LANCZOS,
    )
    return normalized, preview, sharpness_score, camera_metadata


def _image_result(
    output: (
        IngestPhotoSetOutput
        | CalibratePlaneOutput
        | ExtractPartFeaturesOutput
        | InspectFeatureCropOutput
        | CompareCadToPhotoOutput
        | AnalyzeSketchImageOutput
        | AnalyzeModelRendersOutput
    ),
    preview_paths: list[Path],
) -> CallToolResult:
    image_content = [Image(path=path).to_image_content() for path in preview_paths]
    return CallToolResult(
        content=[
            TextContent(type="text", text=output.model_dump_json(indent=2)),
            *image_content,
        ],
        structuredContent={"result": output.model_dump(mode="json")},
    )


def _asset_error(path: str, message: str) -> ErrorPayload:
    return ErrorPayload(
        error_code=OscarErrorCode.ASSET_NOT_FOUND,
        message=message,
        details={"path": path},
        hint="Provide a readable local image path.",
    )


def _blurry_image_error(view: str, score: float, path: str) -> ErrorPayload:
    return ErrorPayload(
        error_code=OscarErrorCode.BLURRY_IMAGE,
        message="Photo sharpness is below the resolution-normalized acceptance threshold.",
        details={
            "view": view,
            "sharpness_score": score,
            "threshold": _BLUR_THRESHOLD,
            "path": path,
        },
        hint="Retake the photo with stable lighting and camera support.",
    )


def _invalid_input_error(
    message: str, details: dict[str, JsonValue] | None = None
) -> ErrorPayload:
    return ErrorPayload(
        error_code=OscarErrorCode.INVALID_GEOMETRY_INPUT,
        message=message,
        details=details or {},
    )


@mcp.tool()
def generate_calibration_mat(
    request: GenerateCalibrationMatInput,
) -> GenerateCalibrationMatOutput | ErrorPayload:
    """Generate a vector, 1:1 printable ArUco calibration mat."""
    store = SessionStore(request.session_id)
    output_path = (
        Path(request.output_path).expanduser().resolve()
        if request.output_path
        else store.session_dir / f"oscar_mat_{request.paper_size}.pdf"
    )
    pdf_path = generate_aruco_mat(
        output_path,
        paper_size=request.paper_size,
        dark_center_inset=request.dark_center_inset,
    )
    asset = store.register_asset(
        pdf_path,
        role="calibration_mat",
        original_filename=pdf_path.name,
        media_type="application/pdf",
    )
    return GenerateCalibrationMatOutput(
        session_id=store.session_id,
        asset_id=asset.asset_id,
        pdf_path=str(pdf_path),
        paper_size=request.paper_size,
    )


@mcp.tool()
def ingest_photo_set(
    request: IngestPhotoSetInput,
) -> IngestPhotoSetOutput | ErrorPayload:
    """Normalize, validate, and register one to three physical-part photographs."""
    store = SessionStore(request.session_id)
    ingested: list[IngestedPhoto] = []
    preview_paths: list[Path] = []
    for photo in request.photos:
        source_path = Path(photo.path).expanduser().resolve()
        if not source_path.is_file():
            return _asset_error(photo.path, "source photograph does not exist")
        try:
            normalized, preview, sharpness_score, exif_metadata = _normalize_photo(source_path)
            camera_metadata = merge_camera_metadata(
                exif_metadata,
                request.camera_metadata,
            )
        except OSError as exc:
            return _invalid_input_error(
                "Photo could not be decoded.",
                {"path": str(source_path), "error": str(exc)},
            )

        if sharpness_score < _BLUR_THRESHOLD:
            return _blurry_image_error(
                photo.view,
                sharpness_score,
                str(source_path),
            )

        with tempfile.TemporaryDirectory(dir=store.session_dir) as temporary_dir:
            temporary_path = Path(temporary_dir)
            normalized_path = temporary_path / f"{photo.view}_normalized.png"
            preview_path = temporary_path / f"{photo.view}_preview.png"
            normalized.save(normalized_path, format="PNG", optimize=True)
            preview.save(preview_path, format="PNG", optimize=True)
            asset = store.register_asset(
                normalized_path,
                role=f"source_photo_{photo.view}",
                original_filename=source_path.name,
                media_type="image/png",
                camera_metadata=camera_metadata,
                distortion_profile_id=request.distortion_profile_id,
            )
            preview_asset = store.register_asset(
                preview_path,
                role=f"source_photo_preview_{photo.view}",
                original_filename=f"{photo.view}_preview.png",
                media_type="image/png",
            )

        preview_paths.append(Path(preview_asset.path))
        ingested.append(
            IngestedPhoto(
                asset=asset,
                view=photo.view,
                preview_asset_id=preview_asset.asset_id,
                preview_path=preview_asset.path,
                width_px=normalized.width,
                height_px=normalized.height,
                sharpness_score=sharpness_score,
                camera_metadata=camera_metadata,
                distortion_profile_id=request.distortion_profile_id,
            )
        )

    output = IngestPhotoSetOutput(session_id=store.session_id, photos=ingested)
    return _image_result(output, preview_paths)


@mcp.tool()
def calibrate_plane(
    request: CalibratePlaneInput,
) -> CalibratePlaneOutput | ErrorPayload:
    """Detect the calibration plane, rectify it, and render a millimeter grid."""
    store = SessionStore.load(request.session_id)
    try:
        source_asset = store.get_asset(request.source_asset_id)
    except FileNotFoundError as exc:
        return ErrorPayload(
            error_code=OscarErrorCode.ASSET_NOT_FOUND,
            message=str(exc),
            details={"asset_id": request.source_asset_id},
        )

    source_image = cv2.imread(source_asset.path, cv2.IMREAD_COLOR)
    if source_image is None:
        return _invalid_input_error(
            "The source asset could not be decoded as an image.",
            {"asset_id": request.source_asset_id, "path": source_asset.path},
        )
    reference = None
    if request.two_point_reference is not None:
        reference = (
            request.two_point_reference.point_a_px,
            request.two_point_reference.point_b_px,
            request.two_point_reference.distance_mm,
        )
    four_point_reference = None
    if request.four_point_reference is not None:
        four_point_reference = (
            request.four_point_reference.top_left_px,
            request.four_point_reference.top_right_px,
            request.four_point_reference.bottom_right_px,
            request.four_point_reference.bottom_left_px,
        )
    camera_metadata = merge_camera_metadata(
        source_asset.camera_metadata,
        request.camera_metadata,
    )
    distortion_profile_id = (
        request.distortion_profile_id or source_asset.distortion_profile_id
    )
    scale_source = (
        request.four_point_reference.scale_source
        if request.four_point_reference is not None
        else (
            request.two_point_reference.scale_source
            if request.two_point_reference is not None
            else (
                "auto_aruco"
                if request.method == "auto_aruco"
                else "a4_corners"
                if request.method == "a4_corners"
                else "other_known_scale"
            )
        )
    )
    try:
        result = rectify_plane(
            source_image,
            method=request.method,
            plane_size_mm=(
                (request.plane_size_mm.width, request.plane_size_mm.height)
                if request.plane_size_mm
                else None
            ),
            two_point_reference=reference,
            four_point_reference=four_point_reference,
            printer_scale_factor=request.printer_scale_factor,
            part_height_mm=request.part_height_mm,
            camera_distance_mm=request.camera_distance_mm,
        )
    except OscarError as exc:
        return ErrorPayload.model_validate(exc.to_dict())

    with tempfile.TemporaryDirectory(dir=store.session_dir) as temporary_dir:
        calibrated_path = Path(temporary_dir) / "rectified.png"
        preview_path = Path(temporary_dir) / "rectified_grid_preview.png"
        if not cv2.imwrite(str(calibrated_path), result.calibrated_image):
            return _invalid_input_error("Calibrated image could not be written.")
        if not cv2.imwrite(str(preview_path), result.preview_image):
            return _invalid_input_error("Calibration preview could not be written.")
        calibrated_asset = store.register_asset(
            calibrated_path,
            role="calibrated_plane",
            original_filename="rectified.png",
            media_type="image/png",
        )
        preview_asset = store.register_asset(
            preview_path,
            role="calibrated_plane_preview",
            original_filename="rectified_grid_preview.png",
            media_type="image/png",
        )
        store.set_calibrated_asset_metadata(
            CalibratedAssetMetadata(
                calibrated_asset_id=calibrated_asset.asset_id,
                px_per_mm=result.px_per_mm,
                plane_size_mm={
                    "width": result.plane_width_mm,
                    "height": result.plane_height_mm,
                },
                camera_metadata=camera_metadata,
                distortion_profile_id=distortion_profile_id,
                scale_source=scale_source,
            )
        )

    output = CalibratePlaneOutput(
        session_id=store.session_id,
        source_asset_id=request.source_asset_id,
        calibrated_asset_id=calibrated_asset.asset_id,
        calibrated_image_path=calibrated_asset.path,
        method=request.method,
        px_per_mm=result.px_per_mm,
        plane_size_mm={
            "width": result.plane_width_mm,
            "height": result.plane_height_mm,
        },
        reprojection_error_mm=result.reprojection_error_mm,
        estimated_scale_uncertainty_mm=result.scale_uncertainty_mm,
        homography_3x3=result.homography_3x3.tolist(),
        warnings=list(result.warnings),
        scale_source=scale_source,
        camera_metadata=camera_metadata,
        distortion_profile_id=distortion_profile_id,
        preview_asset_id=preview_asset.asset_id,
        preview_path=preview_asset.path,
    )
    return _image_result(output, [Path(preview_asset.path)])


@mcp.tool()
def register_distortion_profile(
    request: RegisterDistortionProfileInput,
) -> RegisterDistortionProfileOutput:
    """Persist a measured or known lens distortion profile for reuse in the session."""
    store = SessionStore.load(request.session_id)
    profile = store.set_distortion_profile(request.profile)
    return RegisterDistortionProfileOutput(
        session_id=store.session_id,
        profile=profile,
    )


@mcp.tool()
def list_distortion_profiles(
    request: ListDistortionProfilesInput,
) -> ListDistortionProfilesOutput:
    """List camera/lens distortion profiles already known to this local session."""
    store = SessionStore.load(request.session_id)
    return ListDistortionProfilesOutput(
        session_id=store.session_id,
        profiles=store.list_distortion_profiles(),
    )


@mcp.tool()
def extract_part_features(
    request: ExtractPartFeaturesInput,
) -> ExtractPartFeaturesOutput | ErrorPayload:
    """Segment, decompose, snap, and overlay calibrated 2D part features."""
    store = SessionStore.load(request.session_id)
    try:
        calibrated_asset = store.get_asset(request.calibrated_asset_id)
        metadata = store.get_calibrated_asset_metadata(request.calibrated_asset_id)
    except FileNotFoundError as exc:
        return ErrorPayload(
            error_code=OscarErrorCode.ASSET_NOT_FOUND,
            message=str(exc),
            details={"calibrated_asset_id": request.calibrated_asset_id},
            hint="Calibrate the source photo with calibrate_plane in this session first.",
        )

    image = cv2.imread(calibrated_asset.path, cv2.IMREAD_COLOR)
    if image is None:
        return _invalid_input_error(
            "The calibrated asset could not be decoded as an image.",
            {"asset_id": request.calibrated_asset_id},
        )
    try:
        segmentation = segment_part(image, polarity=request.part_polarity)
    except AmbiguousSegmentationError as exc:
        with tempfile.TemporaryDirectory(dir=store.session_dir) as temporary_dir:
            diagnostic_path = Path(temporary_dir) / "segmentation_diagnostic.png"
            if cv2.imwrite(str(diagnostic_path), exc.diagnostic_mask):
                diagnostic_asset = store.register_asset(
                    diagnostic_path,
                    role="segmentation_diagnostic",
                    original_filename=diagnostic_path.name,
                    media_type="image/png",
                )
                exc.details["diagnostic_mask_asset_id"] = diagnostic_asset.asset_id
                exc.details["diagnostic_mask_path"] = diagnostic_asset.path
        return ErrorPayload.model_validate(exc.to_dict())
    except OscarError as exc:
        return ErrorPayload.model_validate(exc.to_dict())

    image_height_px = image.shape[0]
    outline = fit_outer_contour(
        segmentation.outer_contour,
        image_height_px=image_height_px,
        px_per_mm=metadata.px_per_mm,
    )
    holes, slots = classify_inner_contours(
        segmentation.mask,
        image_height_px=image_height_px,
        px_per_mm=metadata.px_per_mm,
    )
    symmetry_axes = detect_symmetry_axes(
        segmentation.mask,
        image_height_px=image_height_px,
        px_per_mm=metadata.px_per_mm,
    )
    spec = snap_part_spec(
        CanonicalPartSpec(
            outline=outline,
            holes=holes,
            slots=slots,
            symmetry_axes=symmetry_axes,
            source_session_id=store.session_id,
            calibrated_asset_id=request.calibrated_asset_id,
        ),
        profile=request.standard_snap,
    )
    overlay = render_feature_overlay(image, spec, px_per_mm=metadata.px_per_mm)

    with tempfile.TemporaryDirectory(dir=store.session_dir) as temporary_dir:
        overlay_path = Path(temporary_dir) / "part_features_overlay.png"
        mask_path = Path(temporary_dir) / "part_segmentation_mask.png"
        if not cv2.imwrite(str(overlay_path), overlay):
            return _invalid_input_error("Feature overlay could not be written.")
        if not cv2.imwrite(str(mask_path), segmentation.mask):
            return _invalid_input_error("Segmentation mask could not be written.")
        overlay_asset = store.register_asset(
            overlay_path,
            role="feature_overlay",
            original_filename=overlay_path.name,
            media_type="image/png",
        )
        mask_asset = store.register_asset(
            mask_path,
            role="segmentation_mask",
            original_filename=mask_path.name,
            media_type="image/png",
        )
    store.set_latest_spec(spec)
    output = ExtractPartFeaturesOutput(
        session_id=store.session_id,
        calibrated_asset_id=request.calibrated_asset_id,
        spec=spec,
        overlay_asset_id=overlay_asset.asset_id,
        overlay_path=overlay_asset.path,
        mask_asset_id=mask_asset.asset_id,
    )
    return _image_result(output, [Path(overlay_asset.path)])


@mcp.tool()
def inspect_feature_crop(
    request: InspectFeatureCropInput,
) -> InspectFeatureCropOutput | ErrorPayload:
    """Return a full-resolution, locally gridded feature crop."""
    store = SessionStore.load(request.session_id)
    try:
        calibrated_asset = store.get_asset(request.calibrated_asset_id)
        metadata = store.get_calibrated_asset_metadata(request.calibrated_asset_id)
    except FileNotFoundError as exc:
        return ErrorPayload(
            error_code=OscarErrorCode.ASSET_NOT_FOUND,
            message=str(exc),
            details={"calibrated_asset_id": request.calibrated_asset_id},
        )
    if store.context.latest_spec is None:
        return _invalid_input_error(
            "No canonical part specification exists for this session.",
            {"session_id": request.session_id},
        )
    image = cv2.imread(calibrated_asset.path, cv2.IMREAD_UNCHANGED)
    if image is None:
        return _invalid_input_error(
            "The calibrated asset could not be decoded as an image.",
            {"asset_id": request.calibrated_asset_id},
        )
    try:
        crop = render_feature_crop(
            image,
            store.context.latest_spec,
            px_per_mm=metadata.px_per_mm,
            feature_id=request.feature_id,
            bbox_mm=request.bbox_mm,
            padding_mm=request.padding_mm,
            grid_step_mm=request.grid_step_mm,
        )
    except ValueError as exc:
        return _invalid_input_error(str(exc))
    with tempfile.TemporaryDirectory(dir=store.session_dir) as temporary_dir:
        crop_path = Path(temporary_dir) / "feature_crop.png"
        if not cv2.imwrite(
            str(crop_path),
            crop.image,
            [cv2.IMWRITE_PNG_COMPRESSION, 0],
        ):
            return _invalid_input_error("Feature crop could not be written.")
        crop_asset = store.register_asset(
            crop_path,
            role="feature_crop",
            original_filename=crop_path.name,
            media_type="image/png",
        )
    output = InspectFeatureCropOutput(
        session_id=store.session_id,
        calibrated_asset_id=request.calibrated_asset_id,
        feature_id=request.feature_id,
        bbox_mm=crop.bbox_mm,
        crop_asset_id=crop_asset.asset_id,
        crop_path=crop_asset.path,
    )
    return _image_result(output, [Path(crop_asset.path)])


@mcp.tool()
def update_part_context(
    request: UpdatePartContextInput,
) -> UpdatePartContextOutput | ErrorPayload:
    """Persist engineer measurements and semantics without rerunning CV."""
    store = SessionStore.load(request.session_id)
    has_updates = bool(
        request.overrides
        or request.thickness_z_mm is not None
        or request.hole_semantics
        or request.answered_questions
    )
    if store.context.latest_spec is None:
        if has_updates:
            return _invalid_input_error(
                "No canonical part specification exists for this session.",
                {"session_id": request.session_id},
            )
        return UpdatePartContextOutput(
            session_id=store.session_id,
            part_context=store.context,
            spec=None,
        )

    new_overrides = list(request.overrides)
    if request.thickness_z_mm is not None:
        new_overrides.append(
            PartOverride(
                override_id=f"thickness-{uuid4().hex}",
                property_path="thickness_z_mm",
                value=request.thickness_z_mm,
                unit="mm",
                source="engineer_caliper",
            )
        )
    for update in request.hole_semantics:
        new_overrides.extend(_semantics_overrides(update))
    for answered in request.answered_questions:
        new_overrides.append(
            PartOverride(
                override_id=f"question-{uuid4().hex}",
                property_path=f"answered_question:{answered.question_id}",
                value=answered.answer,
                source="engineer_note",
            )
        )

    overrides = (*store.context.overrides, *new_overrides)
    spec = store.context.latest_spec.model_copy(deep=True)
    try:
        for override in overrides:
            spec = _apply_part_override(spec, override)
        spec = recompute_part_spec(spec)
        spec.open_questions_for_engineer = [
            question
            for question in spec.open_questions_for_engineer
            if not _question_was_answered(question.question_id, overrides)
        ]
        thickness_values = [
            override.value
            for override in overrides
            if override.property_path == "thickness_z_mm"
        ]
        if thickness_values:
            spec.suggested_varset = _replace_parameter(
                spec.suggested_varset,
                SuggestedParameter(
                    name="thickness_z_mm",
                    type="length",
                    value=thickness_values[-1],
                    reason="Engineer-confirmed part thickness; overrides CV guesses.",
                ),
            )
    except (TypeError, ValueError) as exc:
        return _invalid_input_error(
            "A part-context override could not be applied.",
            {"message": str(exc)},
        )

    store.context.overrides.extend(new_overrides)
    store.context.latest_spec = spec
    store.save_context()
    return UpdatePartContextOutput(
        session_id=store.session_id,
        part_context=store.context,
        spec=spec,
    )


@mcp.tool()
def compare_cad_to_photo(
    request: CompareCadToPhotoInput,
) -> CompareCadToPhotoOutput | ErrorPayload:
    """Align and compare an orthographic CAD render with the calibrated photo."""
    store = SessionStore.load(request.session_id)
    try:
        calibrated_asset = store.get_asset(request.calibrated_asset_id)
        metadata = store.get_calibrated_asset_metadata(request.calibrated_asset_id)
    except FileNotFoundError as exc:
        return ErrorPayload(
            error_code=OscarErrorCode.ASSET_NOT_FOUND,
            message=str(exc),
            details={"calibrated_asset_id": request.calibrated_asset_id},
        )
    supplied_cad_path = Path(request.cad_render_path).expanduser()
    if not supplied_cad_path.is_absolute():
        return _invalid_input_error(
            "CAD render path must be absolute.",
            {"path": request.cad_render_path},
        )
    cad_path = supplied_cad_path.resolve()
    if not cad_path.is_file():
        return _asset_error(request.cad_render_path, "CAD render does not exist")
    if cad_path.suffix.lower() != ".png":
        return _invalid_input_error(
            "W.A.L.T.E.R. viewport captures must be PNG files.",
            {"path": str(cad_path), "suffix": cad_path.suffix},
        )
    try:
        with cad_path.open("rb") as stream:
            signature = stream.read(len(_PNG_SIGNATURE))
    except OSError as exc:
        return _invalid_input_error(
            "CAD render could not be read.",
            {"path": str(cad_path), "error": str(exc)},
        )
    if signature != _PNG_SIGNATURE:
        return _invalid_input_error(
            "CAD render path does not contain a PNG image.",
            {"path": str(cad_path)},
        )
    photo = cv2.imread(calibrated_asset.path, cv2.IMREAD_COLOR)
    cad_render = cv2.imread(str(cad_path), cv2.IMREAD_COLOR)
    if photo is None or cad_render is None:
        return _invalid_input_error(
            "The photo or CAD render could not be decoded as an image."
        )
    try:
        comparison = compare_cad_images(
            photo,
            cad_render,
            px_per_mm=metadata.px_per_mm,
            threshold_mm=request.threshold_mm,
            max_rotation_deg=request.max_rotation_deg,
            max_translation_mm=request.max_translation_mm,
        )
    except (ValueError, OscarError) as exc:
        if isinstance(exc, OscarError):
            return ErrorPayload.model_validate(exc.to_dict())
        return _invalid_input_error(str(exc))

    with tempfile.TemporaryDirectory(dir=store.session_dir) as temporary_dir:
        overlay_path = Path(temporary_dir) / "cad_photo_diff_overlay.png"
        if not cv2.imwrite(str(overlay_path), comparison.overlay_image):
            return _invalid_input_error("CAD diff overlay could not be written.")
        overlay_asset = store.register_asset(
            overlay_path,
            role="cad_diff_overlay",
            original_filename=overlay_path.name,
            media_type="image/png",
        )
    output = CompareCadToPhotoOutput(
        session_id=store.session_id,
        calibrated_asset_id=request.calibrated_asset_id,
        cad_render_path=str(cad_path),
        iou=comparison.iou,
        mean_contour_error_mm=comparison.mean_contour_error_mm,
        max_contour_error_mm=comparison.max_contour_error_mm,
        worst_deviation_point_mm=comparison.worst_deviation_point_mm,
        passed=comparison.passed,
        threshold_mm=request.threshold_mm,
        overlay_asset_id=overlay_asset.asset_id,
        overlay_path=overlay_asset.path,
    )
    return _image_result(output, [Path(overlay_asset.path)])


@mcp.tool()
def analyze_sketch_image(
    request: AnalyzeSketchImageInput,
) -> AnalyzeSketchImageOutput | ErrorPayload:
    """Analyze an uncalibrated user sketch or dimension photo into topology + ROI crops."""
    store = (
        SessionStore.load(request.session_id)
        if request.session_id is not None
        else SessionStore()
    )
    if request.asset_id is not None:
        try:
            asset = store.get_asset(request.asset_id)
        except FileNotFoundError as exc:
            return ErrorPayload(
                error_code=OscarErrorCode.ASSET_NOT_FOUND,
                message=str(exc),
                details={"asset_id": request.asset_id},
            )
    else:
        assert request.image_path is not None
        supplied = Path(request.image_path).expanduser()
        if not supplied.is_absolute():
            return _invalid_input_error(
                "Sketch image path must be absolute.",
                {"path": request.image_path},
            )
        resolved = supplied.resolve()
        if not resolved.is_file():
            return _asset_error(request.image_path, "Sketch image does not exist")
        try:
            normalized, _, _, camera_metadata = _normalize_photo(resolved)
        except Exception as exc:
            return _invalid_input_error(
                f"Sketch image could not be decoded: {exc}",
                {"path": str(resolved)},
            )
        with tempfile.TemporaryDirectory(dir=store.session_dir) as tmp_dir:
            norm_path = Path(tmp_dir) / f"{resolved.stem}_sketch.png"
            normalized.save(norm_path, format="PNG")
            asset = store.register_asset(
                norm_path,
                role="sketch_source",
                original_filename=resolved.name,
                media_type="image/png",
                camera_metadata=camera_metadata,
            )

    image_bgr = cv2.imread(asset.path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return _invalid_input_error("Sketch asset could not be decoded.")

    try:
        analysis = analyze_sketch(image_bgr, max_crops=request.max_dimension_crops)
    except ValueError as exc:
        return _invalid_input_error(str(exc))

    crop_refs: list[DimensionCropRef] = []
    crop_paths: list[Path] = []
    with tempfile.TemporaryDirectory(dir=store.session_dir) as tmp_dir:
        for crop in analysis.dimension_crops:
            crop_file = Path(tmp_dir) / f"{crop.crop_id.lower()}.png"
            if not cv2.imwrite(str(crop_file), crop.image_bgr):
                continue
            crop_asset = store.register_asset(
                crop_file,
                role="sketch_dimension_crop",
                original_filename=crop_file.name,
                media_type="image/png",
            )
            crop_refs.append(
                DimensionCropRef(
                    crop_id=crop.crop_id,
                    bbox_px=BBoxPx(
                        x_min=crop.bbox_px[0],
                        y_min=crop.bbox_px[1],
                        width=crop.bbox_px[2],
                        height=crop.bbox_px[3],
                    ),
                    area_fraction=crop.area_fraction,
                    crop_asset_id=crop_asset.asset_id,
                    crop_path=crop_asset.path,
                )
            )
            crop_paths.append(Path(crop_asset.path))

    outline_norm = (
        NormalizedBBox(
            x_min=analysis.outline_bbox_norm[0],
            y_min=analysis.outline_bbox_norm[1],
            width=analysis.outline_bbox_norm[2],
            height=analysis.outline_bbox_norm[3],
        )
        if analysis.outline_bbox_norm is not None
        else None
    )
    output = AnalyzeSketchImageOutput(
        session_id=store.session_id,
        source_asset_id=asset.asset_id,
        kind=request.kind,
        width_px=analysis.width_px,
        height_px=analysis.height_px,
        aspect_ratio=analysis.aspect_ratio,
        outline_bbox_norm=outline_norm,
        contour_vertex_count=analysis.contour_vertex_count,
        holes=[
            SketchHoleHint(
                center_nx=h.center_nx,
                center_ny=h.center_ny,
                diameter_ratio=h.diameter_ratio,
                confidence=h.confidence,
            )
            for h in analysis.holes
        ],
        symmetry_horizontal=analysis.symmetry_horizontal,
        symmetry_vertical=analysis.symmetry_vertical,
        dimension_crops=crop_refs,
        crops_included=request.include_crops and bool(crop_paths),
    )
    if request.include_crops and crop_paths:
        return _image_result(output, crop_paths)
    return output


@mcp.tool()
def analyze_model_renders(
    request: AnalyzeModelRendersInput,
) -> AnalyzeModelRendersOutput | ErrorPayload:
    """Inspect model viewport PNGs and optional before/after baselines with compact diff crops."""
    store = (
        SessionStore.load(request.session_id)
        if request.session_id is not None
        else SessionStore()
    )

    def _load_png(raw_path: str) -> tuple[Path, np.ndarray] | ErrorPayload:
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            return _invalid_input_error(
                "Render path must be absolute.", {"path": raw_path}
            )
        resolved = p.resolve()
        if not resolved.is_file():
            return _asset_error(raw_path, "Render image does not exist")
        img = cv2.imread(str(resolved), cv2.IMREAD_COLOR)
        if img is None:
            return _invalid_input_error(
                "Render image could not be decoded.", {"path": str(resolved)}
            )
        return resolved, img

    loaded_renders: list[tuple[Path, np.ndarray]] = []
    for raw in request.render_paths:
        loaded = _load_png(raw)
        if isinstance(loaded, ErrorPayload):
            return loaded
        loaded_renders.append(loaded)

    loaded_baselines: list[tuple[Path, np.ndarray]] = []
    if request.baseline_paths is not None:
        for raw in request.baseline_paths:
            loaded = _load_png(raw)
            if isinstance(loaded, ErrorPayload):
                return loaded
            loaded_baselines.append(loaded)

    render_metrics: list[RenderMetrics] = []
    for resolved, img in loaded_renders:
        m = inspect_single_render(img)
        render_metrics.append(
            RenderMetrics(
                render_path=str(resolved),
                width_px=m.width_px,
                height_px=m.height_px,
                foreground_fraction=m.foreground_fraction,
                edge_density=m.edge_density,
                is_blank=m.is_blank,
                bbox_norm=(
                    NormalizedBBox(
                        x_min=m.bbox_norm[0],
                        y_min=m.bbox_norm[1],
                        width=m.bbox_norm[2],
                        height=m.bbox_norm[3],
                    )
                    if m.bbox_norm is not None
                    else None
                ),
            )
        )

    diffs: list[RenderDiffSummary] = []
    crop_paths: list[Path] = []
    if loaded_baselines:
        with tempfile.TemporaryDirectory(dir=store.session_dir) as tmp_dir:
            for idx, ((r_path, r_img), (b_path, b_img)) in enumerate(
                zip(loaded_renders, loaded_baselines, strict=True), start=1
            ):
                diff_res = compare_render_pair(
                    r_img,
                    b_img,
                    diff_threshold=request.diff_threshold,
                    max_regions=request.max_regions,
                )
                region_refs: list[ChangedRegion] = []
                for reg in diff_res.regions:
                    crop_file = Path(tmp_dir) / f"diff_{idx}_{reg.region_id.lower()}.png"
                    if not cv2.imwrite(str(crop_file), reg.crop_bgr):
                        continue
                    crop_asset = store.register_asset(
                        crop_file,
                        role="render_diff_crop",
                        original_filename=crop_file.name,
                        media_type="image/png",
                    )
                    region_refs.append(
                        ChangedRegion(
                            region_id=reg.region_id,
                            bbox_px=BBoxPx(
                                x_min=reg.bbox_px[0],
                                y_min=reg.bbox_px[1],
                                width=reg.bbox_px[2],
                                height=reg.bbox_px[3],
                            ),
                            area_fraction=reg.area_fraction,
                            crop_asset_id=crop_asset.asset_id,
                            crop_path=crop_asset.path,
                        )
                    )
                    crop_paths.append(Path(crop_asset.path))
                diffs.append(
                    RenderDiffSummary(
                        render_path=str(r_path),
                        baseline_path=str(b_path),
                        changed_fraction=diff_res.changed_fraction,
                        mean_abs_diff=diff_res.mean_abs_diff,
                        max_abs_diff=diff_res.max_abs_diff,
                        identical=diff_res.identical,
                        regions=region_refs,
                    )
                )

    output = AnalyzeModelRendersOutput(
        session_id=store.session_id,
        renders=render_metrics,
        diffs=diffs,
        any_blank=any(r.is_blank for r in render_metrics),
        crops_included=request.include_crops and bool(crop_paths),
    )
    if request.include_crops and crop_paths:
        return _image_result(output, crop_paths)
    return output


def _semantics_overrides(update: HoleSemanticsUpdate) -> list[PartOverride]:
    overrides = [
        PartOverride(
            override_id=f"semantics-{uuid4().hex}",
            target_feature_id=update.feature_id,
            property_path="semantic_type",
            value=update.semantic_type,
            source="confirmed_semantics",
        )
    ]
    if update.depth_mm is not None:
        overrides.append(
            PartOverride(
                override_id=f"depth-{uuid4().hex}",
                target_feature_id=update.feature_id,
                property_path="depth_mm",
                value=update.depth_mm,
                unit="mm",
                source="engineer_caliper",
            )
        )
    return overrides


def _apply_part_override(
    spec: CanonicalPartSpec,
    override: PartOverride,
) -> CanonicalPartSpec:
    result = spec.model_copy(deep=True)
    if override.target_feature_id is None:
        if override.property_path == "thickness_z_mm" or override.property_path.startswith(
            "answered_question:"
        ):
            return result
        raise ValueError(f"unsupported override property: {override.property_path}")

    for feature in result.outline:
        if feature.feature_id != override.target_feature_id:
            continue
        if override.property_path not in {"length_mm", "radius_mm", "snapped_mm", "raw_mm"}:
            raise ValueError(f"unsupported outline property: {override.property_path}")
        feature.snapped_mm = _override_number(override.value)
        return result
    for hole in result.holes:
        if hole.feature_id != override.target_feature_id:
            continue
        if override.property_path in {"diameter_mm", "snapped_mm", "raw_mm"}:
            hole.snapped_mm = _override_number(override.value)
        elif override.property_path == "semantic_type":
            if not isinstance(override.value, str):
                raise ValueError("semantic_type overrides must be strings")
            valid_values = {
                "unknown",
                "through",
                "blind",
                "countersunk",
                "heat_set_insert",
                "through_hole",
                "blind_hole",
                "threaded",
            }
            if override.value not in valid_values:
                raise ValueError(f"unsupported hole semantic type: {override.value}")
            hole.semantic_type = override.value  # type: ignore[assignment]
        elif override.property_path == "depth_mm":
            depth = _override_number(override.value)
            hole.depth_mm = MeasuredMM(raw_mm=depth, snapped_mm=depth, confidence=1.0)
        else:
            raise ValueError(f"unsupported hole property: {override.property_path}")
        return result
    for slot in result.slots:
        if slot.feature_id != override.target_feature_id:
            continue
        measured = _override_number(override.value)
        if override.property_path == "length_mm":
            slot.length.snapped_mm = measured
        elif override.property_path == "width_mm":
            slot.width.snapped_mm = measured
        elif override.property_path == "angle_deg":
            slot.angle_deg = measured
        else:
            raise ValueError(f"unsupported slot property: {override.property_path}")
        return result
    raise ValueError(f"override target is not present in the spec: {override.target_feature_id}")


def _override_number(value: JsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("measurement override must be numeric")
    return float(value)


def _question_was_answered(
    question_id: str,
    overrides: tuple[PartOverride, ...],
) -> bool:
    return any(
        override.property_path == f"answered_question:{question_id}"
        for override in overrides
    )


def _replace_parameter(
    parameters: list[SuggestedParameter],
    parameter: SuggestedParameter,
) -> list[SuggestedParameter]:
    return [item for item in parameters if item.name != parameter.name] + [parameter]


def _forbid_unknown_tool_arguments() -> None:
    """Keep FastMCP's generated wrapper strict, including at the top level."""
    for tool in mcp._tool_manager.list_tools():  # noqa: SLF001
        argument_model = tool.fn_metadata.arg_model
        argument_model.model_config["extra"] = "forbid"
        argument_model.model_rebuild(force=True)
        tool.parameters = argument_model.model_json_schema(by_alias=True)


_forbid_unknown_tool_arguments()


def run_server() -> None:
    mcp.run(transport="stdio")
