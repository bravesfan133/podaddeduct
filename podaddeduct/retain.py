"""Storage janitor: keep podaddeduct a small cache, never an archive.

Rules (applied oldest-first):
1. Per show: keep only the newest `keep_last` episodes with files.
2. Age: drop files older than `delete_after_days`.
3. Global cap: drop least-recently-served files until under `max_cache_gb`.

Deleting files keeps the episode row + ad marks + transcript, so a later
re-request re-downloads and re-cuts in seconds without extra AI cost
(status goes back to `pending` with ranges preserved). Playback still
works immediately: /audio/{id} 302-redirects to the publisher enclosure
until the clean copy is rebuilt, so podcast apps never see a hard failure.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import db
from .cut import all_clean_paths_for

logger = logging.getLogger("podaddeduct.retain")


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _unlink_episode_files(ep: db.Episode) -> bool:
    from .download import complete_marker_for

    removed = False
    paths: list[str | Path | None] = [ep.clean_audio_path, ep.audio_path]
    if ep.audio_path:
        # Download-completeness marker: without it the next run re-fetches.
        paths.append(complete_marker_for(Path(ep.audio_path)))
    for p in paths:
        if p:
            try:
                p_obj = Path(p)
                if p_obj.exists():
                    p_obj.unlink()
                    removed = True
            except OSError:
                pass
    for extra in all_clean_paths_for(ep.id):
        try:
            if extra.exists():
                extra.unlink()
                removed = True
        except OSError:
            pass
    return removed


def _drop_files(ep: db.Episode, *, reason: str) -> bool:
    removed = _unlink_episode_files(ep)
    # Keep ad marks + transcript; reset to pending so next play re-cuts fast.
    db.update_episode(
        ep.id,
        audio_path=None,
        clean_audio_path=None,
        size_bytes=0,
        status="pending" if ep.status in {"ready", "manual"} else ep.status,
        error=None if ep.status in {"ready", "manual"} else ep.error,
    )
    logger.info("evicted episode %s (%s): %s", ep.id, ep.title[:60], reason)
    return removed


def dismiss_episode(episode_id: int) -> db.Episode | None:
    """Delete local audio files for an episode and hide it from feeds/auto-queue."""
    ep = db.get_episode(episode_id)
    if not ep:
        return None
    if ep.status == "working":
        return ep
    _unlink_episode_files(ep)
    try:
        from . import process

        process.clear_ondemand(ep.id)
    except Exception:
        pass
    updated = db.update_episode(
        ep.id,
        audio_path=None,
        clean_audio_path=None,
        size_bytes=0,
        status="dismissed",
        error=None,
    )
    logger.info("dismissed episode %s (%s)", ep.id, ep.title[:60])
    return updated


def _prune_old_transcripts(protected_ids: set[int], *, max_age_days: int = 30) -> int:
    from .config import settings

    tdir = settings.transcripts_dir
    if max_age_days <= 0 or not tdir.exists():
        return 0
    cutoff = time.time() - max_age_days * 86400.0
    pruned = 0
    for p in tdir.glob("*.json"):
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_mtime >= cutoff:
            continue
        head = p.name.split(".", 1)[0]
        if head.isdigit():
            eid = int(head)
            if eid in protected_ids:
                continue
            ep = db.get_episode(eid)
            if ep is not None and ep.status in {"ready", "manual", "working"}:
                continue
        try:
            p.unlink()
            pruned += 1
        except OSError:
            pass
    if pruned:
        logger.info("pruned %d transcript cache file(s) older than %dd", pruned, max_age_days)
    return pruned


def run_janitor(*, exclude_ids: set[int] | None = None, transcript_max_age_days: int = 30) -> dict:
    """Enforce per-show, age, and global-cap rules. Returns a summary."""
    g = db.get_global_settings()
    try:
        default_keep = max(1, int(g.get("keep_last_n") or 5))
    except ValueError:
        default_keep = 5
    try:
        max_age_days = max(0, int(g.get("delete_after_days") or 14))
    except ValueError:
        max_age_days = 14
    try:
        cap_bytes = max(1024**2, float(g.get("max_cache_gb") or 3.0) * 1024**3)
    except ValueError:
        cap_bytes = 3.0 * 1024**3

    active_ids: set[int] = set(exclude_ids or ())
    protected_ids: set[int] = set(exclude_ids or ())
    try:
        from . import process

        active_ids |= process.active_episode_ids()
        protected_ids |= process.protected_episode_ids()
    except Exception:
        pass

    def _is_protected(ep: db.Episode, *, cap_only: bool = False) -> bool:
        if ep.status == "working":
            return True
        return ep.id in (active_ids if cap_only else protected_ids)

    now = datetime.now(timezone.utc)
    evicted = 0

    for feed in db.list_feeds():
        fsettings = db.get_feed_settings(feed)
        # "chapters" mode was removed; keep counts for safety on all shows.
        keep = max(1, int(fsettings.get("keep_last", default_keep) or default_keep))
        eps = db.list_episodes(feed.id)
        # Newest first (pub_ts DESC). Anything past `keep` with files on disk goes.
        for ep in eps[keep:]:
            if _is_protected(ep):
                continue
            if db.served_audio_path(ep):
                if _drop_files(ep, reason=f"keep-last-{keep}"):
                    evicted += 1
        # Age rule within the kept window.
        if max_age_days > 0:
            cutoff = now - timedelta(days=max_age_days)
            for ep in eps[:keep]:
                if _is_protected(ep):
                    continue
                served = _parse_dt(ep.last_served_at) or _parse_dt(ep.updated_at)
                if served and served < cutoff and db.served_audio_path(ep):
                    if _drop_files(ep, reason=f"older-than-{max_age_days}d"):
                        evicted += 1

    # Global cap: least-recently-served first.
    stats = db.storage_stats()
    if stats["bytes"] > cap_bytes:
        candidates: list[tuple[str, db.Episode]] = []
        for feed in db.list_feeds():
            for ep in db.list_episodes(feed.id):
                if _is_protected(ep, cap_only=True):
                    continue
                if db.served_audio_path(ep):
                    key = ep.last_served_at or ep.updated_at or ""
                    candidates.append((key, ep))
        candidates.sort(key=lambda t: t[0])
        for _, ep in candidates:
            if db.storage_stats()["bytes"] <= cap_bytes:
                break
            if _drop_files(ep, reason="over-cache-cap"):
                evicted += 1

    _prune_old_transcripts(protected_ids, max_age_days=transcript_max_age_days)
    stats = db.storage_stats()
    return {"evicted": evicted, "bytes": stats["bytes"], "limit_bytes": stats["limit_bytes"]}


def episode_has_saved_marks(ep: db.Episode) -> bool:
    try:
        data = json.loads(ep.ad_ranges_json or "[]")
    except json.JSONDecodeError:
        return False
    return isinstance(data, list) and len(data) > 0
