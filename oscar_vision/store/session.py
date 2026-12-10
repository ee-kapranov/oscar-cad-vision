"""Persistent local sessions and SHA-256-addressed assets."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

from oscar_vision.schemas import (
    AssetReference,
    CalibratedAssetMetadata,
    CameraMetadata,
    CanonicalPartSpec,
    DistortionProfile,
    PartContext,
    utc_now,
)

_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_CONTEXT_FILENAME = "part_context.json"
_CALIBRATION_METADATA_FILENAME = "calibration_metadata.json"
_DISTORTION_PROFILES_FILENAME = "distortion_profiles.json"
_COPY_BUFFER_SIZE = 1024 * 1024


def default_cache_root() -> Path:
    """Resolve the cache root without allowing the empty environment value."""
    configured = os.environ.get("OSCAR_CACHE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path.cwd() / ".oscar_cache").resolve()


class SessionStore:
    """Own one local session directory and its canonical context."""

    def __init__(self, session_id: str | None = None, cache_dir: str | Path | None = None) -> None:
        selected_id = session_id or uuid4().hex
        if not _SESSION_ID_PATTERN.fullmatch(selected_id):
            raise ValueError("session_id must contain only letters, digits, '_' or '-'")

        self.session_id = selected_id
        self.cache_root = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir is not None
            else default_cache_root()
        )
        self.session_dir = self.cache_root / self.session_id
        self.assets_dir = self.session_dir / "assets"
        self.context_path = self.session_dir / _CONTEXT_FILENAME
        self.calibration_metadata_path = self.session_dir / _CALIBRATION_METADATA_FILENAME
        self.distortion_profiles_path = self.session_dir / _DISTORTION_PROFILES_FILENAME
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.context = self._load_or_create_context()

    @classmethod
    def load(cls, session_id: str, cache_dir: str | Path | None = None) -> SessionStore:
        """Reload an existing session or create a new context for that session ID."""
        return cls(session_id=session_id, cache_dir=cache_dir)

    def _load_or_create_context(self) -> PartContext:
        if not self.context_path.exists():
            context = PartContext(session_id=self.session_id)
            self.save_context(context)
            return context
        payload = json.loads(self.context_path.read_text(encoding="utf-8"))
        context = PartContext.model_validate(payload)
        if context.session_id != self.session_id:
            raise ValueError(
                f"persisted session_id {context.session_id!r} does not match {self.session_id!r}"
            )
        return context

    def save_context(self, context: PartContext | None = None) -> PartContext:
        """Persist the context atomically and update its modification time."""
        selected = context or self.context
        if selected.session_id != self.session_id:
            raise ValueError("cannot persist a context for a different session")
        selected.updated_at = utc_now()
        self._atomic_write_json(self.context_path, selected.model_dump(mode="json"))
        self.context = selected
        return selected

    def register_asset(
        self,
        source_path: str | Path,
        *,
        role: str,
        original_filename: str | None = None,
        media_type: str | None = None,
        camera_metadata: CameraMetadata | None = None,
        distortion_profile_id: str | None = None,
    ) -> AssetReference:
        """Copy a file into the session, index it by SHA-256, and persist it."""
        source = Path(source_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"asset source does not exist: {source}")

        asset_id = self._sha256(source)
        media_type = (
            media_type or mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        )
        suffix = source.suffix.lower()
        destination = self.assets_dir / f"{asset_id}{suffix}"
        if not destination.exists():
            self._atomic_copy(source, destination)

        reference = AssetReference(
            asset_id=asset_id,
            path=str(destination),
            sha256=asset_id,
            original_filename=original_filename or source.name,
            media_type=media_type,
            byte_size=source.stat().st_size,
            role=role,
            created_at=utc_now(),
            camera_metadata=camera_metadata,
            distortion_profile_id=distortion_profile_id,
        )
        self.context.assets[asset_id] = reference
        self.save_context()
        return reference

    def get_asset(self, asset_id: str) -> AssetReference:
        """Resolve an indexed asset and verify that its content still exists."""
        try:
            reference = self.context.assets[asset_id]
        except KeyError as exc:
            raise FileNotFoundError(f"asset is not registered in this session: {asset_id}") from exc
        if not Path(reference.path).is_file():
            raise FileNotFoundError(f"indexed asset is missing from the cache: {reference.path}")
        return reference

    def set_calibrated_asset_metadata(
        self,
        metadata: CalibratedAssetMetadata,
    ) -> CalibratedAssetMetadata:
        """Persist calibration scale atomically for downstream millimeter extraction."""
        payload = self._load_calibration_metadata()
        payload[metadata.calibrated_asset_id] = metadata.model_dump(mode="json")
        self._atomic_write_json(self.calibration_metadata_path, payload)
        return metadata

    def get_calibrated_asset_metadata(self, asset_id: str) -> CalibratedAssetMetadata:
        """Resolve persisted scale metadata for one calibrated asset."""
        payload = self._load_calibration_metadata()
        try:
            return CalibratedAssetMetadata.model_validate(payload[asset_id])
        except KeyError as exc:
            raise FileNotFoundError(
                f"calibration metadata is not registered for asset: {asset_id}"
            ) from exc

    def set_distortion_profile(
        self,
        profile: DistortionProfile,
    ) -> DistortionProfile:
        """Persist a user or known-camera distortion profile atomically."""
        payload = self._load_distortion_profiles()
        payload[profile.profile_id] = profile.model_dump(mode="json")
        self._atomic_write_json(self.distortion_profiles_path, payload)
        return profile

    def get_distortion_profile(self, profile_id: str) -> DistortionProfile:
        """Resolve a persisted distortion profile for later camera reuse."""
        payload = self._load_distortion_profiles()
        try:
            return DistortionProfile.model_validate(payload[profile_id])
        except KeyError as exc:
            raise FileNotFoundError(
                f"distortion profile is not registered: {profile_id}"
            ) from exc

    def list_distortion_profiles(self) -> list[DistortionProfile]:
        """Return persisted distortion profiles in stable profile-ID order."""
        payload = self._load_distortion_profiles()
        return [
            DistortionProfile.model_validate(payload[profile_id])
            for profile_id in sorted(payload)
        ]

    def set_latest_spec(self, spec: CanonicalPartSpec) -> PartContext:
        """Persist the latest canonical extraction result."""
        self.context.latest_spec = spec
        return self.save_context()

    def _load_calibration_metadata(self) -> dict[str, object]:
        if not self.calibration_metadata_path.exists():
            return {}
        payload = json.loads(self.calibration_metadata_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("calibration metadata must be a JSON object")
        return payload

    def _load_distortion_profiles(self) -> dict[str, object]:
        if not self.distortion_profiles_path.exists():
            return {}
        payload = json.loads(self.distortion_profiles_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("distortion profiles must be a JSON object")
        return payload

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(_COPY_BUFFER_SIZE):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _atomic_write_json(path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                json.dump(payload, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    @staticmethod
    def _atomic_copy(source: Path, destination: Path) -> None:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
            shutil.copyfile(source, temporary_path)
            os.replace(temporary_path, destination)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
