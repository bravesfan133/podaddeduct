from __future__ import annotations

import json
import logging
from urllib.parse import urlparse

import httpx

from . import db
from .config import settings
from .secrets import get_webhook_url

logger = logging.getLogger("podaddeduct.webhook")

# Discord message flag: SUPPRESS_EMBEDS (keeps episode links compact without preview cards).
_DISCORD_SUPPRESS_EMBEDS = 1 << 2


def format_duration(seconds: float | None) -> str:
    """Format seconds as M:SS (or H:MM:SS for >= 1 hour), matching MinusPod style."""
    total = max(0, int(round(float(seconds or 0.0))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_cost(cost_usd: float | None) -> str:
    return f"${max(0.0, float(cost_usd or 0.0)):.2f}"


def episode_page_url(episode_id: int) -> str:
    """Build a clickable URL to the episode page using public_base_url or LAN base."""
    raw = (db.runtime_str("public_base_url") or "").strip().rstrip("/")
    base = ""
    if raw:
        host = urlparse(raw).hostname or ""
        if host and host not in {"127.0.0.1", "localhost"}:
            base = raw
    if not base:
        base = settings.resolved_public_base().rstrip("/")
    return f"{base}/episodes/{episode_id}"


def format_episode_ready_message(
    *,
    feed_title: str,
    episode_title: str,
    ads_removed: int,
    time_removed_seconds: float,
    processing_seconds: float,
    cost_usd: float,
    episode_url: str,
) -> str:
    return "\n".join(
        [
            f"✅ **{feed_title}**",
            f"**{episode_title}**",
            f"Ads removed: **{ads_removed}** | Time removed: **{format_duration(time_removed_seconds)}**",
            f"Processing: {format_duration(processing_seconds)} | Cost: {format_cost(cost_usd)}",
            episode_url,
        ]
    )


def format_episode_error_message(
    *,
    feed_title: str,
    episode_title: str,
    error_text: str,
    episode_url: str,
) -> str:
    return "\n".join(
        [
            f"❌ **{feed_title}**",
            f"**{episode_title}**",
            f"Error: {error_text}",
            episode_url,
        ]
    )


def _is_discord_webhook(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in {"discord.com", "discordapp.com", "ptb.discord.com", "canary.discord.com"} and "/api/webhooks/" in parsed.path


def _is_slack_webhook(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "hooks.slack.com"


def build_payload(url: str, content: str, *, event: str, data: dict | None = None) -> dict:
    if _is_discord_webhook(url):
        return {
            "content": content,
            "flags": _DISCORD_SUPPRESS_EMBEDS,
        }
    if _is_slack_webhook(url):
        return {"text": content}
    payload = {"content": content, "text": content, "event": event}
    if data:
        payload.update(data)
    return payload


def send_webhook(
    content: str,
    *,
    url: str | None = None,
    event: str = "episode.ready",
    data: dict | None = None,
    timeout: float = 10.0,
) -> tuple[bool, str]:
    """POST a notification to the configured (or explicit) webhook URL.

    Never raises; returns (ok, detail).
    """
    target = (url if url is not None else (get_webhook_url() or "")).strip()
    if not target:
        return False, "No webhook URL configured."
    if not target.startswith(("http://", "https://")):
        return False, "Webhook URL must start with http:// or https://."
    payload = build_payload(target, content, event=event, data=data)
    try:
        resp = httpx.post(target, json=payload, timeout=timeout)
        if 200 <= resp.status_code < 300:
            return True, f"HTTP {resp.status_code}"
        detail = (resp.text or "").strip()[:200]
        return False, f"HTTP {resp.status_code}" + (f": {detail}" if detail else "")
    except Exception as exc:
        return False, str(exc)[:200]


def notify_episode_ready(
    episode_id: int,
    *,
    processing_seconds: float | None = None,
    cost_usd: float | None = None,
) -> bool:
    """Send a completion notification for an episode if a webhook URL is configured."""
    if not get_webhook_url():
        return False
    ep = db.get_episode(episode_id)
    if not ep:
        return False
    feed = db.get_feed(ep.feed_id)
    feed_title = (feed.title or feed.slug) if feed else "Podcast"
    ep_title = ep.title or f"Episode {ep.id}"
    ranges = db.get_ad_ranges(ep)
    ads_removed = len(ranges)
    time_removed = sum(max(0.0, float(r.get("end", 0.0)) - float(r.get("start", 0.0))) for r in ranges)

    metrics: dict = {}
    try:
        parsed_metrics = json.loads(ep.metrics_json or "{}")
        if isinstance(parsed_metrics, dict):
            metrics = parsed_metrics
    except (json.JSONDecodeError, TypeError):
        metrics = {}

    if cost_usd is None:
        cost_usd = float(metrics.get("cost_usd") or 0.0)
    if processing_seconds is None:
        processing_seconds = sum(
            float(metrics.get(k) or 0.0)
            for k in ("stt_seconds", "cues_seconds", "llm_seconds", "cut_seconds")
        )

    url = episode_page_url(ep.id)
    msg = format_episode_ready_message(
        feed_title=feed_title,
        episode_title=ep_title,
        ads_removed=ads_removed,
        time_removed_seconds=time_removed,
        processing_seconds=processing_seconds,
        cost_usd=cost_usd,
        episode_url=url,
    )
    ok, detail = send_webhook(
        msg,
        event="episode.ready",
        data={
            "episode_id": ep.id,
            "feed_title": feed_title,
            "episode_title": ep_title,
            "ads_removed": ads_removed,
            "time_removed_seconds": round(time_removed, 2),
            "processing_seconds": round(float(processing_seconds), 2),
            "cost_usd": round(float(cost_usd), 6),
            "episode_url": url,
        },
    )
    if not ok:
        logger.warning("episode %s webhook notification failed: %s", episode_id, detail)
    return ok


def notify_episode_error(episode_id: int, error_text: str) -> bool:
    """Send a failure notification for an episode if a webhook URL is configured."""
    if not get_webhook_url():
        return False
    ep = db.get_episode(episode_id)
    if not ep:
        return False
    feed = db.get_feed(ep.feed_id)
    feed_title = (feed.title or feed.slug) if feed else "Podcast"
    ep_title = ep.title or f"Episode {ep.id}"
    url = episode_page_url(ep.id)
    msg = format_episode_error_message(
        feed_title=feed_title,
        episode_title=ep_title,
        error_text=(error_text or "Processing failed.")[:300],
        episode_url=url,
    )
    ok, detail = send_webhook(
        msg,
        event="episode.error",
        data={
            "episode_id": ep.id,
            "feed_title": feed_title,
            "episode_title": ep_title,
            "error": (error_text or "")[:300],
            "episode_url": url,
        },
    )
    if not ok:
        logger.warning("episode %s error webhook notification failed: %s", episode_id, detail)
    return ok


def send_test_webhook(url: str | None = None) -> tuple[bool, str]:
    """Send a test notification to verify the webhook URL works."""
    target = (url or "").strip() or (get_webhook_url() or "").strip()
    if not target:
        return False, "No webhook URL configured."
    msg = "\n".join(
        [
            "✅ **podaddeduct**",
            "**Test notification**",
            "Webhook notifications are connected and ready for new episodes.",
        ]
    )
    return send_webhook(msg, url=target, event="webhook.test")
