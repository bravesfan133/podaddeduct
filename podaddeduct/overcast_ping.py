"""Ping Overcast so it re-crawls one show's private feed right after a new episode is ready.

Overcast only learns about new items when its crawler fetches the feed, which for
low-subscriber feeds can be hours apart. https://overcast.fm/podcasterinfo documents
a rate-limited ping API: `urlprefix` (required) + optional `urlcontains`.

We send the public base + "/f/" as the prefix and "/feeds/<slug>.xml" as the
substring, so the secret feed token is never sent to Overcast or logged, and only
the one show that changed is matched.
"""
from __future__ import annotations

import logging
import time
from urllib.parse import urlparse

import httpx

from . import db

logger = logging.getLogger("podaddeduct.overcast")

OVERCAST_PING_URL = "https://overcast.fm/ping"
_last_ping: dict[str, float] = {}


def reset_ping_debounce() -> None:
    """Clear per-feed ping debounce timestamps (used by tests)."""
    _last_ping.clear()


def _http_post(url: str, *, data: dict[str, str], timeout: float):
    """Single seam for the outbound request (tests patch this, not global httpx)."""
    return httpx.post(url, data=data, timeout=timeout)


def overcast_public_base() -> str:
    """Same base the app uses for Overcast feed URLs (app.overcast_base), minus the
    request-derived LAN fallback: configured public base > active Tailscale Funnel."""
    from .app import configured_public_base, funnel_base_url

    return (configured_public_base() or funnel_base_url() or "").strip().rstrip("/")


def build_ping_params(base: str, slug: str) -> dict[str, str] | None:
    """Return Overcast ping params, or None when Overcast could not reach the feed anyway."""
    base = (base or "").strip().rstrip("/")
    slug = (slug or "").strip()
    parsed = urlparse(base)
    if parsed.scheme != "https" or not parsed.hostname or not slug:
        return None
    if parsed.hostname in {"localhost", "127.0.0.1"}:
        return None
    # Subscribed URL shape: f"{base}/f/{token}/feeds/{slug}.xml" (see app._show_dict).
    return {"urlprefix": f"{base}/f/", "urlcontains": f"/feeds/{slug}.xml"}


def invalidate_feed_cache(slug: str) -> None:
    """Drop this show's rendered-feed cache so Overcast's follow-up crawl is fresh."""
    from .app import _feed_cache

    for key in [k for k in list(_feed_cache) if k and k[0] == slug]:
        _feed_cache.pop(key, None)


def ping_overcast_for_episode(
    episode_id: int,
    *,
    timeout: float = 10.0,
    min_interval_s: float = 120.0,
) -> bool:
    """Ask Overcast to re-crawl the feed containing this episode. Never raises."""
    try:
        ep = db.get_episode(episode_id)
        feed = db.get_feed(ep.feed_id) if ep else None
        if not feed:
            return False
        invalidate_feed_cache(feed.slug)
        now = time.monotonic()
        last = _last_ping.get(feed.slug)
        if min_interval_s > 0 and last is not None and (now - last) < min_interval_s:
            logger.debug("episode %s overcast ping debounced for %s", episode_id, feed.slug)
            return False
        params = build_ping_params(overcast_public_base(), feed.slug)
        if not params:
            logger.info("episode %s overcast ping skipped: no public https base", episode_id)
            return False
        resp = _http_post(OVERCAST_PING_URL, data=params, timeout=timeout)
        if 200 <= resp.status_code < 300:
            _last_ping[feed.slug] = now
            logger.info("episode %s overcast ping ok (HTTP %s) for %s", episode_id, resp.status_code, feed.slug)
            return True
        logger.warning("episode %s overcast ping HTTP %s for %s", episode_id, resp.status_code, feed.slug)
        return False
    except Exception as exc:
        logger.warning("episode %s overcast ping failed: %s", episode_id, str(exc)[:200])
        return False
