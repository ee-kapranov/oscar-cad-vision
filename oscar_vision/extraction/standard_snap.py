"""Apply conservative engineering standards without discarding raw measurements."""

from __future__ import annotations

from typing import Literal

from oscar_vision.schemas import CanonicalPartSpec, OpenQuestion, SuggestedParameter

SnapProfile = Literal["metric_fdm", "metric_cnc", "none"]


def snap_part_spec(
    spec: CanonicalPartSpec,
    *,
    profile: SnapProfile,
) -> CanonicalPartSpec:
    """Return a copied specification populated with profile-specific snapped values."""
    snapped = spec.model_copy(deep=True)
    increment = {"metric_fdm": 0.5, "metric_cnc": 0.1, "none": None}[profile]
    snapped_outline = []
    for feature in snapped.outline:
        snapped_value = None if increment is None else _nearest(feature.raw_mm, increment)
        snapped_outline.append(feature.model_copy(update={"snapped_mm": snapped_value}))
    snapped.outline = snapped_outline

    for hole in snapped.holes:
        hole_increment = 0.1 if increment is not None else None
        hole.snapped_mm = (
            None if hole_increment is None else _nearest(hole.raw_mm, hole_increment)
        )
    for slot in snapped.slots:
        slot.length.snapped_mm = (
            None if increment is None else _nearest(slot.length.raw_mm, increment)
        )
        slot.width.snapped_mm = (
            None if increment is None else _nearest(slot.width.raw_mm, increment)
        )

    return recompute_part_spec(snapped)


def recompute_part_spec(spec: CanonicalPartSpec) -> CanonicalPartSpec:
    """Rebuild derived parameters and questions without changing measurements."""
    recomputed = spec.model_copy(deep=True)
    recomputed.suggested_varset = _suggest_parameters(recomputed)
    generated = _open_questions(recomputed)
    generated_ids = {question.question_id for question in generated}
    existing_custom = [
        question
        for question in recomputed.open_questions_for_engineer
        if question.question_id not in generated_ids and question.answer is None
    ]
    existing_generated = {
        question.question_id: question
        for question in recomputed.open_questions_for_engineer
        if question.answer is None
    }
    recomputed.open_questions_for_engineer = existing_custom + [
        existing_generated.get(question.question_id, question)
        for question in generated
        if not _is_semantics_answered(recomputed, question.related_feature_ids)
    ]
    return recomputed


def _nearest(value: float, increment: float) -> float:
    return round(value / increment) * increment


def _is_semantics_answered(
    spec: CanonicalPartSpec,
    related_feature_ids: list[str],
) -> bool:
    if not related_feature_ids:
        return False
    semantic_types = {
        feature.feature_id: feature.semantic_type
        for feature in (*spec.holes, *spec.slots)
    }
    return all(
        semantic_types.get(feature_id, "unknown") != "unknown"
        for feature_id in related_feature_ids
    )


def _suggest_parameters(spec: CanonicalPartSpec) -> list[SuggestedParameter]:
    parameters: list[SuggestedParameter] = []
    points = [
        point
        for feature in spec.outline
        for point in (feature.start_mm, feature.end_mm)
    ]
    if points:
        x_values = [point.x for point in points]
        y_values = [point.y for point in points]
        parameters.extend(
            (
                SuggestedParameter(
                    name="overall_width_mm",
                    type="length",
                    value=round(max(x_values) - min(x_values), 3),
                    reason="Draft measured overall outline width from calibrated endpoints.",
                ),
                SuggestedParameter(
                    name="overall_height_mm",
                    type="length",
                    value=round(max(y_values) - min(y_values), 3),
                    reason="Draft measured overall outline height from calibrated endpoints.",
                ),
            )
        )
    for feature in spec.outline:
        suffix = "radius" if feature.type == "arc" else "length"
        parameters.append(
            SuggestedParameter(
                name=f"{feature.feature_id}_{suffix}_mm",
                type="length",
                value=feature.snapped_mm if feature.snapped_mm is not None else feature.raw_mm,
                source_feature_id=feature.feature_id,
                reason=f"Draft {suffix} from {feature.feature_id}; confirm against caliper data.",
            )
        )
    for hole in spec.holes:
        parameters.append(
            SuggestedParameter(
                name=f"{hole.feature_id}_diameter_mm",
                type="length",
                value=hole.snapped_mm if hole.snapped_mm is not None else hole.raw_mm,
                source_feature_id=hole.feature_id,
                reason=(
                    "Draft circular-hole diameter; semantic type remains unknown."
                    if hole.semantic_type == "unknown"
                    else f"Engineer-confirmed semantic type: {hole.semantic_type}."
                ),
            )
        )
    for slot in spec.slots:
        parameters.extend(
            (
                SuggestedParameter(
                    name=f"{slot.feature_id}_length_mm",
                    type="length",
                    value=(
                        slot.length.snapped_mm
                        if slot.length.snapped_mm is not None
                        else slot.length.raw_mm
                    ),
                    source_feature_id=slot.feature_id,
                    reason="Draft capsule-slot overall length.",
                ),
                SuggestedParameter(
                    name=f"{slot.feature_id}_width_mm",
                    type="length",
                    value=(
                        slot.width.snapped_mm
                        if slot.width.snapped_mm is not None
                        else slot.width.raw_mm
                    ),
                    source_feature_id=slot.feature_id,
                    reason="Draft capsule-slot width.",
                ),
                SuggestedParameter(
                    name=f"{slot.feature_id}_angle_deg",
                    type="angle",
                    value=slot.angle_deg,
                    source_feature_id=slot.feature_id,
                    reason="Draft capsule-slot major-axis angle.",
                ),
            )
        )
    return parameters


def _open_questions(spec: CanonicalPartSpec) -> list[OpenQuestion]:
    questions = [
        OpenQuestion(
            question_id=f"Q_{hole.feature_id}_semantics",
            question=f"What is the hole manufacturing semantics for {hole.feature_id}?",
            related_feature_ids=[hole.feature_id],
        )
        for hole in spec.holes
    ]
    questions.extend(
        OpenQuestion(
            question_id=f"Q_{slot.feature_id}_semantics",
            question=f"Is {slot.feature_id} a through slot or a blind slot?",
            related_feature_ids=[slot.feature_id],
        )
        for slot in spec.slots
    )
    return questions
