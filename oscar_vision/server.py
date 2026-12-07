"""FastMCP server entry point for O.S.C.A.R."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import CallToolResult, TextContent
from PIL import Image as PillowImage
from PIL import ImageOps
from pydantic import JsonValue

from oscar_vision.calibration.aruco_mat import generate_aruco_mat
from oscar_vision.calibration.rectify import rectify_plane
from oscar_vision.errors import OscarError, OscarErrorCode
from oscar_vision.schemas import (
    CalibratePlaneInput,
    CalibratePlaneOutput,
    CompareCadToPhotoInput,
    CompareCadToPhotoOutput,
    ErrorPayload,
    ExtractPartFeaturesInput,
    ExtractPartFeaturesOutput,
    GenerateCalibrationMatInput,
    GenerateCalibrationMatOutput,
    IngestedPhoto,
    IngestPhotoSetInput,
    IngestPhotoSetOutput,
    InspectFeatureCropInput,
    InspectFeatureCropOutput,
    UpdatePartContextInput,
    UpdatePartContextOutput,
)
from oscar_vision.store.session import SessionStore

mcp = FastMCP("oscar-cad-vision")
_BLUR_THRESHOLD = 35.0
_PREVIEW_MAX_DIMENSION_PX = 1024


def _not_implemented(tool_name: str) -> ErrorPayload:
    error = OscarError(
        code=OscarErrorCode.NOT_IMPLEMENTED,
        message=f"{tool_name} is not implemented in the Sprint 0 scaffold.",
        details={"tool": tool_name, "sprint": 0},
        hint="This tool is intentionally pending a later O.S.C.A.R. sprint.",
    )
    return ErrorPayload.model_validate(error.to_dict())


def _normalize_photo(source_path: Path) -> tuple[PillowImage.Image, PillowImage.Image, float]:
    with PillowImage.open(source_path) as source:
        normalized = ImageOps.exif_transpose(source).convert("RGB")
        normalized.load()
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
    return normalized, preview, sharpness_score


def _image_result(
    output: IngestPhotoSetOutput | CalibratePlaneOutput,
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
            normalized, preview, sharpness_score = _normalize_photo(source_path)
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
        preview_asset_id=preview_asset.asset_id,
        preview_path=preview_asset.path,
    )
    return _image_result(output, [Path(preview_asset.path)])


@mcp.tool()
def extract_part_features(
    request: ExtractPartFeaturesInput,
) -> ExtractPartFeaturesOutput | ErrorPayload:
    """Extract canonical 2D part features in a future sprint."""
    return _not_implemented("extract_part_features")


@mcp.tool()
def inspect_feature_crop(
    request: InspectFeatureCropInput,
) -> InspectFeatureCropOutput | ErrorPayload:
    """Return a high-resolution feature crop in a future sprint."""
    return _not_implemented("inspect_feature_crop")


@mcp.tool()
def update_part_context(
    request: UpdatePartContextInput,
) -> UpdatePartContextOutput | ErrorPayload:
    """Persist engineer overrides and recompute the specification in a future sprint."""
    return _not_implemented("update_part_context")


@mcp.tool()
def compare_cad_to_photo(
    request: CompareCadToPhotoInput,
) -> CompareCadToPhotoOutput | ErrorPayload:
    """Compare a CAD render to the calibrated photograph in a future sprint."""
    return _not_implemented("compare_cad_to_photo")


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
