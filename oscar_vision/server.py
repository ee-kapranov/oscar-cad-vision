"""FastMCP server entry point for O.S.C.A.R."""

from mcp.server.fastmcp import FastMCP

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
    IngestPhotoSetInput,
    IngestPhotoSetOutput,
    InspectFeatureCropInput,
    InspectFeatureCropOutput,
    UpdatePartContextInput,
    UpdatePartContextOutput,
)

mcp = FastMCP("oscar-cad-vision")


def _not_implemented(tool_name: str) -> ErrorPayload:
    error = OscarError(
        code=OscarErrorCode.NOT_IMPLEMENTED,
        message=f"{tool_name} is not implemented in the Sprint 0 scaffold.",
        details={"tool": tool_name, "sprint": 0},
        hint="This tool is intentionally pending a later O.S.C.A.R. sprint.",
    )
    return ErrorPayload.model_validate(error.to_dict())


@mcp.tool()
def generate_calibration_mat(
    request: GenerateCalibrationMatInput,
) -> GenerateCalibrationMatOutput | ErrorPayload:
    """Generate a printable calibration mat in a future sprint."""
    return _not_implemented("generate_calibration_mat")


@mcp.tool()
def ingest_photo_set(
    request: IngestPhotoSetInput,
) -> IngestPhotoSetOutput | ErrorPayload:
    """Register and validate a set of physical-part photographs in a future sprint."""
    return _not_implemented("ingest_photo_set")


@mcp.tool()
def calibrate_plane(
    request: CalibratePlaneInput,
) -> CalibratePlaneOutput | ErrorPayload:
    """Rectify a photographed calibration plane in a future sprint."""
    return _not_implemented("calibrate_plane")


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
