from __future__ import annotations

import hashlib
import logging
import re
from email.utils import format_datetime, parsedate_to_datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import feedparser
import httpx

from .config import settings
from .cut import audio_mime_for_path
from . import db
from .ptranscript import parse_transcript_tags, pick_transcript

logger = logging.getLogger("podaddeduct.feeds")

SLUG_RE = re.compile(r"[^a-z0-9]+")


def enclosure_version(ep: db.Episode, served: Path | None = None) -> int:
    """Cache-bust token for enclosure URLs so players redownload after a recut."""
    path = served
    if path is None:
        path = db.served_audio_path(ep)
    if path is not None:
        try:
            return int(Path(path).stat().st_mtime)
        except OSError:
            pass
    # Fall back to updated_at epoch if parseable, else 0.
    raw = (ep.updated_at or "").strip()
    if raw:
        try:
            return int(parsedate_to_datetime(raw).timestamp())
        except Exception:
            try:
                # ISO-ish timestamps stored by the app
                from datetime import datetime

                return int(datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp())
            except Exception:
                pass
    return 0


def enclosure_url_for(
    ep: db.Episode,
    public_base: str,
    served: Path | None = None,
    *,
    feed_token: str | None = None,
) -> str:
    v = enclosure_version(ep, served)
    prefix = f"/f/{feed_token}" if feed_token else ""
    base = f"{public_base.rstrip('/')}{prefix}/audio/{ep.id}"
    return f"{base}?v={v}" if v else base


def player_guid(ep: db.Episode) -> str:
    """GUID unique to this app so Overcast doesn't merge with the publisher feed."""
    return f"podaddeduct-{ep.id}"


def _pubdate_out(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    try:
        dt = parsedate_to_datetime(text)
        text = format_datetime(dt)
    except Exception:
        pass
    return text.replace(" -0000", " GMT").replace(" +0000", " GMT")


def slugify(text: str, fallback: str = "feed") -> str:
    s = SLUG_RE.sub("-", text.lower()).strip("-")
    return s[:60] or fallback


def slug_for_upstream(url: str, title: str = "") -> str:
    base = slugify(title) if title else "feed"
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    candidate = f"{base}-{digest}"
    # Ensure uniqueness
    existing = db.get_feed_by_slug(candidate)
    if not existing:
        return candidate
    n = 2
    while db.get_feed_by_slug(f"{candidate}-{n}"):
        n += 1
    return f"{candidate}-{n}"


async def fetch_feed_bytes(url: str) -> bytes:
    async with httpx.AsyncClient(
        timeout=60.0,
        follow_redirects=True,
        headers={"User-Agent": settings.user_agent},
    ) as client:
        try:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.content
        except httpx.DecodingError as exc:
            logger.warning("Feed %s gzip/deflate decoding failed (%s); retrying uncompressed", url, exc)
            resp = await client.get(
                url,
                headers={"User-Agent": settings.user_agent, "Accept-Encoding": "identity"},
            )
            resp.raise_for_status()
            return resp.content


def parse_feed(content: bytes, href: str | None = None) -> feedparser.FeedParserDict:
    return feedparser.parse(content, response_headers={"content-location": href} if href else None)


def entry_enclosure(entry: Any) -> str | None:
    if getattr(entry, "enclosures", None):
        for enc in entry.enclosures:
            href = enc.get("href") or enc.get("url")
            if href:
                return str(href)
    links = getattr(entry, "links", None) or []
    for link in links:
        if link.get("rel") == "enclosure" and link.get("href"):
            return str(link["href"])
    return None


def entry_guid(entry: Any, enclosure: str) -> str:
    return str(getattr(entry, "id", None) or getattr(entry, "guid", None) or enclosure)


def entry_pub_date(entry: Any) -> str | None:
    for key in ("published", "updated", "created"):
        val = getattr(entry, key, None)
        if val:
            return str(val)
    return None


def transcript_for_entry(entry: Any, enclosure: str, tag_map: dict) -> tuple[str | None, str | None]:
    """Best publisher transcript link for an entry, or (None, None)."""
    guid = entry_guid(entry, enclosure)
    links = tag_map.get(guid) or tag_map.get(enclosure) or []
    best = pick_transcript(links)
    if not best:
        return None, None
    return best["url"], best["type"]


def _xml_text(value: str | None) -> str:
    if not value:
        return ""
    # Collapse whitespace so huge HTML descriptions stay valid/small for picky apps
    cleaned = " ".join(str(value).split())
    return escape(cleaned)


def rewrite_feed_xml(
    parsed: feedparser.FeedParserDict,
    *,
    feed: db.Feed,
    episodes_by_guid: dict[str, db.Episode],
    public_base: str,
    item_limit: int | None = None,
) -> str:
    channel_title = _xml_text(feed.title or parsed.feed.get("title") or feed.slug)
    channel_desc = _xml_text(parsed.feed.get("description") or feed.description or "")
    channel_link = escape(parsed.feed.get("link") or public_base)
    author = _xml_text(
        parsed.feed.get("author") or parsed.feed.get("publisher") or feed.author or channel_title
    )
    language = escape(parsed.feed.get("language") or "en-us")
    image = ""
    image_href = ""
    if parsed.feed.get("image", {}).get("href"):
        image_href = parsed.feed.image.href
    elif parsed.feed.get("itunes_image", {}).get("href"):
        image_href = parsed.feed.itunes_image.href
    if not image_href and feed.artwork_url:
        image_href = feed.artwork_url
    if image_href:
        href = escape(image_href)
        image = f"<itunes:image href=\"{href}\"/>\n    <image><url>{href}</url></image>"

    limit = item_limit if item_limit is not None else db.runtime_int("feed_item_limit", minimum=0, maximum=5000)
    entries = list(parsed.entries[:limit]) if limit > 0 else list(parsed.entries)

    # Every tracked episode is listed, newest first — exactly like a normal
    # podcast feed. Tapping an unready episode makes the player retry
    # /audio/{id} until the clean file is ready (strict: upstream bytes
    # with ads are never served). Entries with no local row yet are
    # skipped rather than linked upstream.
    items: list[str] = []
    for entry in entries:
        enclosure = entry_enclosure(entry)
        if not enclosure:
            continue
        guid = entry_guid(entry, enclosure)
        ep = episodes_by_guid.get(guid)
        if ep is None:
            continue
        title = _xml_text(getattr(entry, "title", None) or ep.title or "Episode")
        desc = _xml_text(
            getattr(entry, "summary", None)
            or getattr(entry, "description", None)
            or ep.description
            or ""
        )
        pub = entry_pub_date(entry) or ""
        pub_out = _pubdate_out(pub)

        # Every listed episode is playable, so the enclosure always points
        # at our server — upstream bytes are never referenced.
        # ?v=mtime changes after each recut so podcast apps redownload.
        enc_url = enclosure_url_for(ep, public_base)

        length = "0"
        mime = "audio/mpeg"
        if getattr(entry, "enclosures", None):
            enc0 = entry.enclosures[0]
            length = str(enc0.get("length") or "0")
            mime = str(enc0.get("type") or mime)
        served = db.served_audio_path(ep)
        if served:
            try:
                length = str(served.stat().st_size)
            except OSError:
                pass
            enc_url = enclosure_url_for(ep, public_base, served)
            mime = audio_mime_for_path(served)

        duration_tag = ""
        itunes_duration = getattr(entry, "itunes_duration", None)
        if ep.duration_seconds:
            secs = int(ep.duration_seconds)
            duration_tag = f"<itunes:duration>{secs}</itunes:duration>"
        elif itunes_duration:
            duration_tag = f"<itunes:duration>{escape(str(itunes_duration))}</itunes:duration>"

        items.append(
            f"""
    <item>
      <title>{title}</title>
      <description>{desc}</description>
      <itunes:title>{title}</itunes:title>
      <itunes:summary>{desc}</itunes:summary>
      <itunes:author>{author}</itunes:author>
      <itunes:explicit>false</itunes:explicit>
      {duration_tag}
      <guid isPermaLink="false">{escape(player_guid(ep))}</guid>
      <link>{escape(enc_url)}</link>
      <pubDate>{escape(pub_out)}</pubDate>
      <enclosure url="{escape(enc_url)}" length="{escape(length)}" type="{escape(mime)}" />
    </item>"""
        )

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
  xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
  xmlns:content="http://purl.org/rss/1.0/modules/content/"
  xmlns:podcast="https://podcastindex.org/namespace/1.0">
  <channel>
    <title>{channel_title}</title>
    <link>{channel_link}</link>
    <language>{language}</language>
    <description>{channel_desc}</description>
    <itunes:author>{author}</itunes:author>
    <itunes:summary>{channel_desc}</itunes:summary>
    <itunes:explicit>false</itunes:explicit>
    {image}
    {''.join(items)}
  </channel>
</rss>
"""


def generate_custom_feed_xml(
    feed: db.Feed,
    episodes: list[db.Episode],
    public_base: str,
    *,
    feed_token: str | None = None,
) -> str:
    """Build a lightweight RSS 2.0 feed from local episode rows.

    No upstream XML is required. Callers should pass Ready episodes so
    podcast apps only see playable clean files.
    """
    channel_title = _xml_text(feed.title or feed.slug)
    channel_desc = _xml_text(feed.description or "")
    channel_link = escape(public_base.rstrip("/"))
    author = _xml_text(feed.author or channel_title)
    image = ""
    if feed.artwork_url:
        href = escape(feed.artwork_url)
        image = f'<itunes:image href="{href}"/>\n    <image><url>{href}</url></image>'

    default_fmt = db.runtime_str("audio_format") or settings.audio_format
    items: list[str] = []
    for ep in episodes:
        title = _xml_text(ep.title or "Episode")
        desc = _xml_text(ep.description or "")
        pub_out = _pubdate_out(ep.pub_date or "")

        enc_url = enclosure_url_for(ep, public_base, feed_token=feed_token)
        length = str(ep.size_bytes or 0)
        served = db.served_audio_path(ep)
        if served:
            try:
                length = str(served.stat().st_size)
            except OSError:
                pass
            enc_url = enclosure_url_for(ep, public_base, served, feed_token=feed_token)
        mime = audio_mime_for_path(served, fallback_format=default_fmt)

        duration_tag = ""
        if ep.duration_seconds:
            duration_tag = f"<itunes:duration>{int(ep.duration_seconds)}</itunes:duration>"

        items.append(
            f"""
    <item>
      <title>{title}</title>
      <description>{desc}</description>
      <itunes:title>{title}</itunes:title>
      <itunes:summary>{desc}</itunes:summary>
      <itunes:author>{author}</itunes:author>
      <itunes:explicit>false</itunes:explicit>
      {duration_tag}
      <guid isPermaLink="false">{escape(player_guid(ep))}</guid>
      <link>{escape(enc_url)}</link>
      <pubDate>{escape(pub_out)}</pubDate>
      <enclosure url="{escape(enc_url)}" length="{escape(length)}" type="{escape(mime)}" />
    </item>"""
        )

    if not items:
        placeholder_path = Path(__file__).parent / "static" / "placeholder.mp3"
        try:
            ph_size = str(placeholder_path.stat().st_size)
        except OSError:
            ph_size = "4406"
        base = public_base.rstrip("/")
        ph_url = f"{base}/f/{feed_token}/placeholder.mp3" if feed_token else f"{base}/placeholder.mp3"
        try:
            from datetime import datetime, timezone
            from email.utils import format_datetime

            dt = datetime.fromisoformat(feed.created_at) if feed.created_at else datetime.now(timezone.utc)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ph_pub = format_datetime(dt)
        except Exception:
            ph_pub = "Thu, 01 Jan 2026 00:00:00 +0000"
        items.append(
            f"""
    <item>
      <title>Subscribed — waiting for next new episode</title>
      <description>PodAdDeduct is monitoring this show. New episodes will appear here automatically once ads are removed.</description>
      <itunes:title>Subscribed — waiting for next new episode</itunes:title>
      <itunes:summary>PodAdDeduct is monitoring this show. New episodes will appear here automatically once ads are removed.</itunes:summary>
      <itunes:author>{author}</itunes:author>
      <itunes:explicit>false</itunes:explicit>
      <itunes:duration>1</itunes:duration>
      <guid isPermaLink="false">podaddeduct-placeholder:{feed.id}</guid>
      <link>{escape(ph_url)}</link>
      <pubDate>{escape(ph_pub)}</pubDate>
      <enclosure url="{escape(ph_url)}" length="{escape(ph_size)}" type="audio/mpeg" />
    </item>"""
        )

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
  xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
  xmlns:content="http://purl.org/rss/1.0/modules/content/">
  <channel>
    <title>{channel_title}</title>
    <link>{channel_link}</link>
    <language>en-us</language>
    <description>{channel_desc}</description>
    <itunes:author>{author}</itunes:author>
    <itunes:summary>{channel_desc}</itunes:summary>
    <itunes:explicit>false</itunes:explicit>
    {image}
    {''.join(items)}
  </channel>
</rss>
"""
