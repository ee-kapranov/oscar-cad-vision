"""Structured error codes and exceptions for O.S.C.A.R."""

from enum import StrEnum
from typing import Any


class OscarErrorCode(StrEnum):
    BLURRY_IMAGE = "BLURRY_IMAGE"
    MARKERS_NOT_FOUND = "MARKERS_NOT_FOUND"
    HIGH_REPROJECTION_ERROR = "HIGH_REPROJECTION_ERROR"
    CONTOUR_EXTRACTION_AMBIGUOUS = "CONTOUR_EXTRACTION_AMBIGUOUS"
    ASSET_NOT_FOUND = "ASSET_NOT_FOUND"
    INVALID_GEOMETRY_INPUT = "INVALID_GEOMETRY_INPUT"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"


class OscarError(Exception):
    """Domain error carrying a machine-readable code and remediation hint."""

    def __init__(
        self,
        code: OscarErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code.value,
            "message": self.message,
            "details": self.details,
            "hint": self.hint,
        }
