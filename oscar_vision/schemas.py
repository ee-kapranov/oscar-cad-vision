"""Strict Pydantic v2 data contracts for O.S.C.A.R. MCP tools."""

from datetime import UTC, datetime
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from oscar_vision.errors import OscarErrorCode


def utc_now() -> datetime:
    """Return the current UTC time."""
    return datetime.now(UTC)


class StrictModel(BaseModel):
    """Base schema forbidding unknown fields to prevent contract drift."""

    model_config = ConfigDict(extra="forbid")


class PointMM(StrictModel):
    x: float
    y: float


class PlaneSizeMM(StrictModel):
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)


class BBoxMM(StrictModel):
    x_min: float
    y_min: float
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)


class MeasuredMM(StrictModel):
    raw_mm: float
    snapped_mm: float | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)


class CameraMetadata(StrictModel):
    make: str | None = None
    model: str | None = None
    lens_make: str | None = None
    lens_model: str | None = None
    focal_length_mm: float | None = Field(default=None, gt=0)
    focal_length_35mm_mm: float | None = Field(default=None, gt=0)
    sensor_width_mm: float | None = Field(default=None, gt=0)
    sensor_height_mm: float | None = Field(default=None, gt=0)
    exif_orientation: int | None = Field(default=None, ge=1, le=8)
    source: Literal["exif", "user", "exif_and_user"] = "exif"


class DistortionProfile(StrictModel):
    profile_id: str = Field(..., min_length=1)
    camera_make: str | None = None
    camera_model: str | None = None
    lens_make: str | None = None
    lens_model: str | None = None
    focal_length_mm: float | None = Field(default=None, gt=0)
    focal_length_35mm_mm: float | None = Field(default=None, gt=0)
    coefficients: list[float] = Field(default_factory=list)
    source: Literal["user", "known_database", "calibration"] = "user"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=utc_now)


class OutlineLineSegment(StrictModel):
    type: Literal["line"]
    feature_id: str = Field(..., min_length=1)
    start_mm: PointMM
    end_mm: PointMM
    raw_mm: float
    snapped_mm: float | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    fit_error_max_mm: float = Field(..., ge=0.0)


class OutlineArcSegment(StrictModel):
    type: Literal["arc"]
    feature_id: str = Field(..., min_length=1)
    center_mm: PointMM
    start_mm: PointMM
    end_mm: PointMM
    raw_mm: float = Field(..., gt=0.0)
    snapped_mm: float | None = Field(default=None, gt=0.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    start_angle_deg: float
    end_angle_deg: float
    fit_error_max_mm: float = Field(..., ge=0.0)


OutlineSegment: TypeAlias = Annotated[
    OutlineLineSegment | OutlineArcSegment,
    Field(discriminator="type"),
]


class HoleFeature(StrictModel):
    feature_id: str = Field(..., min_length=1)
    center_mm: PointMM
    raw_mm: float = Field(..., gt=0.0)
    snapped_mm: float | None = Field(default=None, gt=0.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    semantic_type: Literal[
        "unknown",
        "through",
        "blind",
        "countersunk",
        "heat_set_insert",
        "through_hole",
        "blind_hole",
        "threaded",
    ] = "unknown"
    depth_mm: MeasuredMM | None = None


class SlotFeature(StrictModel):
    feature_id: str = Field(..., min_length=1)
    center_mm: PointMM
    length: MeasuredMM
    width: MeasuredMM
    angle_deg: float
    confidence: float = Field(..., ge=0.0, le=1.0)
    semantic_type: Literal["unknown", "through_slot", "blind_slot"] = "unknown"


class SymmetryAxis(StrictModel):
    start_mm: PointMM
    end_mm: PointMM
    angle_deg: float
    confidence: float = Field(..., ge=0.0, le=1.0)


class SuggestedParameter(StrictModel):
    name: str = Field(..., min_length=1)
    type: Literal["length", "angle", "float", "integer", "boolean", "string"]
    value: str | int | float | bool
    source_feature_id: str | None = None
    reason: str | None = None


class OpenQuestion(StrictModel):
    question_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    related_feature_ids: list[str] = Field(default_factory=list)
    answer: str | None = None


class CanonicalPartSpec(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    units: Literal["mm"] = "mm"
    coordinate_system: Literal["cartesian_right_handed_y_up"] = (
        "cartesian_right_handed_y_up"
    )
    angle_units: Literal["deg_ccw"] = "deg_ccw"
    outline: list[OutlineSegment] = Field(default_factory=list)
    holes: list[HoleFeature] = Field(default_factory=list)
    slots: list[SlotFeature] = Field(default_factory=list)
    symmetry_axes: list[SymmetryAxis] = Field(default_factory=list)
    suggested_varset: list[SuggestedParameter] = Field(default_factory=list)
    open_questions_for_engineer: list[OpenQuestion] = Field(default_factory=list)
    source_session_id: str | None = None
    calibrated_asset_id: str | None = None


class AssetReference(StrictModel):
    asset_id: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)
    sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    original_filename: str | None = None
    media_type: str = Field(..., min_length=1)
    byte_size: int = Field(..., ge=0)
    role: str = Field(..., min_length=1)
    created_at: datetime
    camera_metadata: CameraMetadata | None = None
    distortion_profile_id: str | None = None


class CalibratedAssetMetadata(StrictModel):
    calibrated_asset_id: str = Field(..., min_length=1)
    px_per_mm: float = Field(..., gt=0)
    plane_size_mm: PlaneSizeMM
    camera_metadata: CameraMetadata | None = None
    distortion_profile_id: str | None = None
    scale_source: Literal[
        "auto_aruco",
        "a4_corners",
        "cutting_mat",
        "square_grid",
        "ruler",
        "caliper",
        "scale_bar",
        "other_known_scale",
    ] = "other_known_scale"


class PartOverride(StrictModel):
    override_id: str = Field(..., min_length=1)
    target_feature_id: str | None = None
    property_path: str = Field(..., min_length=1)
    value: JsonValue
    unit: str | None = None
    source: Literal["engineer_caliper", "engineer_note", "confirmed_semantics"] = (
        "engineer_caliper"
    )
    created_at: datetime = Field(default_factory=utc_now)


class PartContext(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    session_id: str = Field(..., min_length=1)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    assets: dict[str, AssetReference] = Field(default_factory=dict)
    overrides: list[PartOverride] = Field(default_factory=list)
    latest_spec: CanonicalPartSpec | None = None

    @model_validator(mode="after")
    def validate_asset_index(self) -> "PartContext":
        for key, asset in self.assets.items():
            if key != asset.asset_id:
                raise ValueError(f"asset map key {key!r} does not match {asset.asset_id!r}")
        return self


class ErrorPayload(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    error_code: OscarErrorCode
    message: str
    details: dict[str, JsonValue] = Field(default_factory=dict)
    hint: str | None = None


class CalibrationResult(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    session_id: str
    source_asset_id: str
    calibrated_asset_id: str
    calibrated_image_path: str
    method: Literal["auto_aruco", "a4_corners", "two_points"]
    px_per_mm: float = Field(..., gt=0)
    plane_size_mm: PlaneSizeMM
    origin_mode: Literal["part_bbox_bottom_left", "plane_bottom_left"] = (
        "part_bbox_bottom_left"
    )
    reprojection_error_mm: float = Field(..., ge=0)
    estimated_scale_uncertainty_mm: float = Field(..., ge=0)
    homography_3x3: list[list[float]]
    warnings: list[str] = Field(default_factory=list)
    scale_source: Literal[
        "auto_aruco",
        "a4_corners",
        "cutting_mat",
        "square_grid",
        "ruler",
        "caliper",
        "scale_bar",
        "other_known_scale",
    ] = "other_known_scale"
    camera_metadata: CameraMetadata | None = None
    distortion_profile_id: str | None = None


class VisualDiffResult(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    session_id: str
    calibrated_asset_id: str
    cad_render_path: str
    alignment_method: Literal["contour_icp_2d"] = "contour_icp_2d"
    iou: float = Field(..., ge=0.0, le=1.0)
    mean_contour_error_mm: float = Field(..., ge=0.0)
    max_contour_error_mm: float = Field(..., ge=0.0)
    worst_deviation_point_mm: tuple[float, float]
    passed: bool
    threshold_mm: float = Field(..., gt=0.0)
    overlay_asset_id: str
    overlay_path: str = Field(..., min_length=1)


class GenerateCalibrationMatInput(StrictModel):
    paper_size: Literal["a4", "a3"] = "a4"
    session_id: str | None = None
    output_path: str | None = None
    dark_center_inset: bool = False


class GenerateCalibrationMatOutput(StrictModel):
    session_id: str
    asset_id: str
    pdf_path: str
    paper_size: Literal["a4", "a3"]
    marker_dictionary: Literal["DICT_4X4_50"] = "DICT_4X4_50"
    marker_ids: tuple[Literal[0], Literal[1], Literal[2], Literal[3]] = (0, 1, 2, 3)
    verification_bar_mm: float = 100.0


class PhotoInput(StrictModel):
    view: Literal["top", "side", "iso"]
    path: str = Field(..., min_length=1)


class IngestPhotoSetInput(StrictModel):
    photos: list[PhotoInput] = Field(..., min_length=1, max_length=3)
    session_id: str | None = None
    camera_metadata: CameraMetadata | None = None
    distortion_profile_id: str | None = None

    @model_validator(mode="after")
    def unique_views(self) -> "IngestPhotoSetInput":
        views = [photo.view for photo in self.photos]
        if len(views) != len(set(views)):
            raise ValueError("each photo view may only be registered once")
        return self


class IngestedPhoto(StrictModel):
    asset: AssetReference
    view: Literal["top", "side", "iso"]
    preview_asset_id: str
    preview_path: str
    width_px: int = Field(..., gt=0)
    height_px: int = Field(..., gt=0)
    sharpness_score: float = Field(..., ge=0.0)
    camera_metadata: CameraMetadata | None = None
    distortion_profile_id: str | None = None


class IngestPhotoSetOutput(StrictModel):
    session_id: str
    photos: list[IngestedPhoto]
    warnings: list[str] = Field(default_factory=list)


class CalibrationReferencePoints(StrictModel):
    point_a_px: tuple[float, float]
    point_b_px: tuple[float, float]
    distance_mm: float = Field(..., gt=0)
    scale_source: Literal["ruler", "caliper", "scale_bar", "other_known_scale"] = (
        "other_known_scale"
    )


class PlaneCornerReference(StrictModel):
    top_left_px: tuple[float, float]
    top_right_px: tuple[float, float]
    bottom_right_px: tuple[float, float]
    bottom_left_px: tuple[float, float]
    scale_source: Literal["cutting_mat", "square_grid", "a4_corners"] = "cutting_mat"


class CalibratePlaneInput(StrictModel):
    session_id: str
    source_asset_id: str
    method: Literal["auto_aruco", "a4_corners", "two_points", "four_points"] = "auto_aruco"
    plane_size_mm: PlaneSizeMM | None = None
    two_point_reference: CalibrationReferencePoints | None = None
    four_point_reference: PlaneCornerReference | None = None
    camera_metadata: CameraMetadata | None = None
    distortion_profile_id: str | None = None
    printer_scale_factor: float = Field(default=1.0, gt=0)
    part_height_mm: float | None = Field(default=None, ge=0)
    camera_distance_mm: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def require_two_point_reference(self) -> "CalibratePlaneInput":
        if self.method == "two_points" and self.two_point_reference is None:
            raise ValueError("two_point_reference is required for two_points calibration")
        if self.method == "four_points" and self.four_point_reference is None:
            raise ValueError("four_point_reference is required for four_points calibration")
        if self.method == "four_points" and self.plane_size_mm is None:
            raise ValueError("plane_size_mm is required for four_points calibration")
        return self


class CalibratePlaneOutput(CalibrationResult):
    preview_asset_id: str
    preview_path: str


class ExtractPartFeaturesInput(StrictModel):
    session_id: str
    calibrated_asset_id: str
    standard_snap: Literal["metric_fdm", "metric_cnc", "none"] = "metric_cnc"
    part_polarity: Literal["dark_on_light", "light_on_dark", "auto"] = "auto"


class ExtractPartFeaturesOutput(StrictModel):
    session_id: str
    calibrated_asset_id: str
    spec: CanonicalPartSpec
    overlay_asset_id: str
    overlay_path: str
    mask_asset_id: str | None = None
    warnings: list[str] = Field(default_factory=list)


class InspectFeatureCropInput(StrictModel):
    session_id: str
    calibrated_asset_id: str
    feature_id: str | None = None
    bbox_mm: BBoxMM | None = None
    padding_mm: float = Field(default=2.0, ge=0)
    grid_step_mm: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def require_single_region_selector(self) -> "InspectFeatureCropInput":
        if (self.feature_id is None) == (self.bbox_mm is None):
            raise ValueError("provide exactly one of feature_id or bbox_mm")
        return self


class InspectFeatureCropOutput(StrictModel):
    session_id: str
    calibrated_asset_id: str
    feature_id: str | None = None
    bbox_mm: BBoxMM
    crop_asset_id: str
    crop_path: str


class HoleSemanticsUpdate(StrictModel):
    feature_id: str
    semantic_type: Literal[
        "unknown",
        "through",
        "blind",
        "countersunk",
        "heat_set_insert",
        "through_hole",
        "blind_hole",
        "threaded",
    ]
    depth_mm: float | None = Field(default=None, ge=0)
    note: str | None = None


class AnsweredQuestion(StrictModel):
    question_id: str
    answer: str


class UpdatePartContextInput(StrictModel):
    session_id: str
    overrides: list[PartOverride] = Field(default_factory=list)
    thickness_z_mm: float | None = Field(default=None, gt=0)
    hole_semantics: list[HoleSemanticsUpdate] = Field(default_factory=list)
    answered_questions: list[AnsweredQuestion] = Field(default_factory=list)


class UpdatePartContextOutput(StrictModel):
    session_id: str
    part_context: PartContext
    spec: CanonicalPartSpec | None = None


class CompareCadToPhotoInput(StrictModel):
    session_id: str
    calibrated_asset_id: str
    cad_render_path: str = Field(..., min_length=1)
    threshold_mm: float = Field(default=0.3, gt=0)
    max_rotation_deg: float = Field(default=5.0, ge=0)
    max_translation_mm: float = Field(default=10.0, ge=0)


class CompareCadToPhotoOutput(VisualDiffResult):
    pass


class RegisterDistortionProfileInput(StrictModel):
    session_id: str
    profile: DistortionProfile


class RegisterDistortionProfileOutput(StrictModel):
    session_id: str
    profile: DistortionProfile


class ListDistortionProfilesInput(StrictModel):
    session_id: str


class ListDistortionProfilesOutput(StrictModel):
    session_id: str
    profiles: list[DistortionProfile] = Field(default_factory=list)


class BBoxPx(StrictModel):
    x_min: int = Field(..., ge=0)
    y_min: int = Field(..., ge=0)
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class NormalizedBBox(StrictModel):
    x_min: float = Field(..., ge=0.0, le=1.0)
    y_min: float = Field(..., ge=0.0, le=1.0)
    width: float = Field(..., gt=0.0, le=1.0)
    height: float = Field(..., gt=0.0, le=1.0)


class SketchHoleHint(StrictModel):
    center_nx: float = Field(..., ge=0.0, le=1.0)
    center_ny: float = Field(..., ge=0.0, le=1.0)
    diameter_ratio: float = Field(..., gt=0.0)
    confidence: float = Field(..., ge=0.0, le=1.0)


class DimensionCropRef(StrictModel):
    crop_id: str = Field(..., min_length=1)
    bbox_px: BBoxPx
    area_fraction: float = Field(..., gt=0.0, le=1.0)
    crop_asset_id: str = Field(..., min_length=1)
    crop_path: str = Field(..., min_length=1)


class AnalyzeSketchImageInput(StrictModel):
    session_id: str | None = None
    image_path: str | None = None
    asset_id: str | None = None
    kind: Literal["auto", "sketch", "dimension_photo"] = "auto"
    max_dimension_crops: int = Field(default=8, ge=1, le=24)
    include_crops: bool = False

    @model_validator(mode="after")
    def require_single_source(self) -> "AnalyzeSketchImageInput":
        if (self.image_path is None) == (self.asset_id is None):
            raise ValueError("provide exactly one of image_path or asset_id")
        if self.asset_id is not None and not self.session_id:
            raise ValueError("session_id is required when asset_id is provided")
        return self


class AnalyzeSketchImageOutput(StrictModel):
    session_id: str
    source_asset_id: str
    kind: Literal["auto", "sketch", "dimension_photo"]
    width_px: int = Field(..., gt=0)
    height_px: int = Field(..., gt=0)
    aspect_ratio: float = Field(..., gt=0.0)
    outline_bbox_norm: NormalizedBBox | None = None
    contour_vertex_count: int = Field(..., ge=0)
    holes: list[SketchHoleHint] = Field(default_factory=list)
    symmetry_horizontal: float = Field(..., ge=0.0, le=1.0)
    symmetry_vertical: float = Field(..., ge=0.0, le=1.0)
    dimension_crops: list[DimensionCropRef] = Field(default_factory=list)
    crops_included: bool = False


class AnalyzeModelRendersInput(StrictModel):
    session_id: str | None = None
    render_paths: list[str] = Field(..., min_length=1, max_length=12)
    baseline_paths: list[str] | None = None
    diff_threshold: int = Field(default=12, ge=1, le=255)
    max_regions: int = Field(default=6, ge=1, le=16)
    include_crops: bool = False

    @model_validator(mode="after")
    def check_baseline_length(self) -> "AnalyzeModelRendersInput":
        if (
            self.baseline_paths is not None
            and len(self.baseline_paths) != len(self.render_paths)
        ):
            raise ValueError("baseline_paths length must match render_paths length")
        return self


class RenderMetrics(StrictModel):
    render_path: str = Field(..., min_length=1)
    width_px: int = Field(..., gt=0)
    height_px: int = Field(..., gt=0)
    foreground_fraction: float = Field(..., ge=0.0, le=1.0)
    edge_density: float = Field(..., ge=0.0, le=1.0)
    is_blank: bool
    bbox_norm: NormalizedBBox | None = None


class ChangedRegion(StrictModel):
    region_id: str = Field(..., min_length=1)
    bbox_px: BBoxPx
    area_fraction: float = Field(..., gt=0.0, le=1.0)
    crop_asset_id: str = Field(..., min_length=1)
    crop_path: str = Field(..., min_length=1)


class RenderDiffSummary(StrictModel):
    render_path: str = Field(..., min_length=1)
    baseline_path: str = Field(..., min_length=1)
    changed_fraction: float = Field(..., ge=0.0, le=1.0)
    mean_abs_diff: float = Field(..., ge=0.0)
    max_abs_diff: int = Field(..., ge=0, le=255)
    identical: bool
    regions: list[ChangedRegion] = Field(default_factory=list)


class AnalyzeModelRendersOutput(StrictModel):
    session_id: str
    renders: list[RenderMetrics] = Field(default_factory=list)
    diffs: list[RenderDiffSummary] = Field(default_factory=list)
    any_blank: bool
    crops_included: bool = False


ToolInput: TypeAlias = (
    GenerateCalibrationMatInput
    | IngestPhotoSetInput
    | CalibratePlaneInput
    | ExtractPartFeaturesInput
    | InspectFeatureCropInput
    | UpdatePartContextInput
    | CompareCadToPhotoInput
    | RegisterDistortionProfileInput
    | ListDistortionProfilesInput
    | AnalyzeSketchImageInput
    | AnalyzeModelRendersInput
)

ToolOutput: TypeAlias = (
    GenerateCalibrationMatOutput
    | IngestPhotoSetOutput
    | CalibratePlaneOutput
    | ExtractPartFeaturesOutput
    | InspectFeatureCropOutput
    | UpdatePartContextOutput
    | CompareCadToPhotoOutput
    | RegisterDistortionProfileOutput
    | ListDistortionProfilesOutput
    | AnalyzeSketchImageOutput
    | AnalyzeModelRendersOutput
    | ErrorPayload
)
