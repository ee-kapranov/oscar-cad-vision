import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from oscar_vision import __version__
from oscar_vision.errors import OscarError, OscarErrorCode
from oscar_vision.schemas import PlaneSizeMM


def test_version_defined() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with pyproject.open("rb") as stream:
        project_version = tomllib.load(stream)["project"]["version"]
    assert __version__ == project_version


def test_strict_model_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PlaneSizeMM(width=100.0, height=50.0, unexpected=1)  # type: ignore[call-arg]


def test_error_serialization() -> None:
    err = OscarError(
        code=OscarErrorCode.MARKERS_NOT_FOUND,
        message="Only 3 of 4 ArUco markers detected.",
        details={"detected_ids": [0, 1, 2]},
        hint="Retake photo with all 4 corners visible or use two_points fallback.",
    )
    payload = err.to_dict()
    assert payload["error_code"] == "MARKERS_NOT_FOUND"
    assert payload["details"]["detected_ids"] == [0, 1, 2]


def test_release_bundle_requires_clean_tagged_commit(tmp_path: Path) -> None:
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "build_release_bundle.py"
    spec = importlib.util.spec_from_file_location("oscar_build_release", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    repo = Path(__file__).resolve().parents[2]
    with pytest.raises(RuntimeError):
        mod.build_release_bundle(repo, tmp_path / "dist")
