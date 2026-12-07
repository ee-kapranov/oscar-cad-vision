"""TTL cleanup for O.S.C.A.R. session caches."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

from oscar_vision.schemas import StrictModel
from oscar_vision.store.session import default_cache_root


class CacheCleanupResult(StrictModel):
    removed_session_ids: list[str]
    retained_session_ids: list[str]
    removed_bytes: int


def cleanup_expired_sessions(
    cache_dir: str | Path | None = None,
    *,
    ttl: timedelta = timedelta(days=7),
    now: datetime | None = None,
) -> CacheCleanupResult:
    """Delete cache session directories older than the configured TTL."""
    if ttl < timedelta(0):
        raise ValueError("ttl must not be negative")

    root = Path(cache_dir).expanduser().resolve() if cache_dir is not None else default_cache_root()
    if not root.exists():
        return CacheCleanupResult(
            removed_session_ids=[],
            retained_session_ids=[],
            removed_bytes=0,
        )

    reference_time = now or datetime.now(UTC)
    if reference_time.tzinfo is None:
        reference_time = reference_time.replace(tzinfo=UTC)
    removed: list[str] = []
    retained: list[str] = []
    removed_bytes = 0

    for session_dir in sorted(root.iterdir()):
        if not session_dir.is_dir() or session_dir.is_symlink():
            continue
        latest_mtime = max(
            (path.stat().st_mtime for path in session_dir.rglob("*") if path.is_file()),
            default=session_dir.stat().st_mtime,
        )
        modified_at = datetime.fromtimestamp(latest_mtime, UTC)
        if reference_time - modified_at <= ttl:
            retained.append(session_dir.name)
            continue
        size_bytes = sum(
            path.stat().st_size for path in session_dir.rglob("*") if path.is_file()
        )
        shutil.rmtree(session_dir)
        removed.append(session_dir.name)
        removed_bytes += size_bytes

    return CacheCleanupResult(
        removed_session_ids=removed,
        retained_session_ids=retained,
        removed_bytes=removed_bytes,
    )


def cleanup_cache(
    cache_dir: str | Path | None = None,
    *,
    ttl_hours: float = 24.0 * 7,
    now: datetime | None = None,
) -> CacheCleanupResult:
    """Convenience wrapper accepting TTL in hours."""
    return cleanup_expired_sessions(
        cache_dir,
        ttl=timedelta(hours=ttl_hours),
        now=now,
    )
