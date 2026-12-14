from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import shutil
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import db
from podaddeduct import __version__ as APP_VERSION
from .chapters import build_chapters_json
from .config import settings
from .feeds import (
    entry_enclosure,
    entry_guid,
    entry_pub_date,
    fetch_feed_bytes,
    generate_custom_feed_xml,
    parse_feed,
    slug_for_upstream,
    transcript_for_entry,
)
from .process import enqueue_episode, ensure_worker, friendly_error, get_queue_details
from .secrets import (
    get_app_password,
    get_feed_token,
    gemini_key_status,
    groq_key_status,
    password_source,
    rotate_feed_token,
    set_app_password,
    set_gemini_api_key,
    set_groq_api_key,
    set_webhook_url,
    webhook_url_status,
)
from .webhook import send_test_webhook
from .tailscale_funnel import (
    active_base_url as funnel_base_url,
    ensure_funnel,
    get_funnel_status,
)

logger = logging.getLogger("podaddeduct")
logging.basicConfig(level=logging.INFO)
# Keep Discord webhook tokens and noisy HTTP traces out of stderr logs.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

from contextlib import asynccontextmanager


async def _ensure_funnel_bg() -> None:
    try:
        st = await asyncio.to_thread(ensure_funnel, token=get_feed_token(), port=settings.port)
        if st.active:
            _feed_cache.clear()
    except Exception:
        logger.exception("Tailscale Funnel auto-setup failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    await ensure_worker()
    global _poll_task, _funnel_task
    _poll_task = asyncio.create_task(_poll_loop())
    _funnel_task = asyncio.create_task(_ensure_funnel_bg())
    try:
        from .stt import backend_status

        st = backend_status()
        if st["ok"]:
            logger.info("STT backend OK: tool=%s script=%s model=%s ffmpeg=%s",
                        st["tool_resolved"], st["script"], st["model"], st["ffmpeg"])
        else:
            logger.warning("STT backend BROKEN: %s (see /api/health)", st)
    except Exception:
        logger.exception("STT self-check failed")
    try:
        from .decode import vaapi_available

        logger.info("VAAPI (N100 iGPU): %s", "yes" if vaapi_available() else "no")
    except Exception:
        logger.exception("VAAPI self-check failed")
    yield
    if _poll_task:
        _poll_task.cancel()
    if _funnel_task:
        _funnel_task.cancel()


app = FastAPI(title="podaddeduct", lifespan=lifespan)


@app.middleware("http")
async def _funnel_path_isolation(request: Request, call_next):
    """Defense-in-depth: never expose the Web UI over Tailscale Funnel (.ts.net).

    Only /f/{token}/... routes are reachable via Tailscale Funnel; local LAN/localhost
    retains full Web UI access with no password required.
    """
    raw_host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(":")[0].lower()
    if raw_host.endswith(".ts.net"):
        path = request.url.path or ""
        if not path.startswith("/f/"):
            return PlainTextResponse("Not found", status_code=404)
    return await call_next(request)


app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

_poll_task: asyncio.Task | None = None
_funnel_task: asyncio.Task | None = None


def configured_public_base() -> str:
    """Admin-configured base URL from the UI (kv) or env. "" = auto-detect."""
    raw = (db.runtime_str("public_base_url") or "").strip().rstrip("/")
    if not raw:
        return ""
    from urllib.parse import urlparse as _urlparse

    host = _urlparse(raw).hostname or ""
    if host in {"127.0.0.1", "localhost"} or not host:
        return ""
    return raw


def public_base(request: Request) -> str:
    """URL phones must use. Configured value wins; else the Host header the
    client actually hit (how tunnels work with no config); else LAN detect."""
    conf = configured_public_base()
    if conf:
        return conf
    host = request.headers.get("host") or ""
    if host and not host.startswith("127.0.0.1") and not host.startswith("localhost"):
        scheme = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
        return f"{scheme}://{host}".rstrip("/")
    return settings.resolved_public_base()


def overcast_base(request: Request) -> str:
    """Base URL for secret-token Overcast links: explicit config > active Tailscale Funnel > LAN."""
    conf = configured_public_base()
    if conf:
        return conf
    ts_url = funnel_base_url()
    if ts_url:
        return ts_url
    return public_base(request)


def _feed_artwork(parsed) -> str:
    try:
        if parsed.feed.get("image", {}).get("href"):
            return str(parsed.feed.image.href)
        if parsed.feed.get("itunes_image", {}).get("href"):
            return str(parsed.feed.itunes_image.href)
    except Exception:
        pass
    return ""


# Rendered-feed cache: podcast apps poll aggressively. Local SQLite generation
# is already fast; a short TTL avoids rebuilding identical XML on every hit.
_feed_cache: dict[tuple[str, str, str], tuple[float, bytes]] = {}
_FEED_TTL = 60.0


def _valid_feed_token(token: str) -> bool:
    expected = get_feed_token()
    return bool(token and expected and hmac.compare_digest(token, expected))


async def render_feed_response(
    feed: db.Feed,
    request: Request,
    *,
    feed_token: str | None = None,
) -> Response:
    """Serve a custom RSS feed from local SQLite — no upstream I/O.

    Every Ready episode is listed (capped by feed_item_limit). Enclosures
    always point at our server (never raw upstream URLs). GUIDs are namespaced
    to this app so Overcast does not merge them with the publisher's original show.
    """
    import time

    base = overcast_base(request) if feed_token else public_base(request)
    cache_key = (feed.slug, base, feed_token or "")
    hit = _feed_cache.get(cache_key)
    if hit and time.monotonic() - hit[0] < _FEED_TTL:
        return Response(
            content=hit[1],
            media_type="application/rss+xml; charset=utf-8",
            headers={"Cache-Control": "public, max-age=60"},
        )

    # Fresh row so title/artwork/description reflect the latest background sync.
    feed = db.get_feed(feed.id) or feed
    limit = db.runtime_int("feed_item_limit", minimum=0, maximum=5000)
    fs = db.get_feed_settings(feed)
    include_back = bool(fs.get("include_back_catalog", False))
    if include_back:
        episodes = [
            e for e in db.list_episodes(feed.id)
            if e.status != "dismissed"
        ]
    else:
        episodes = [
            e for e in db.list_episodes(feed.id)
            if e.status in {"ready", "manual"}
        ]
    if limit > 0:
        episodes = episodes[:limit]
    xml = generate_custom_feed_xml(feed, episodes, base, feed_token=feed_token)
    content = xml.encode("utf-8")
    _feed_cache[cache_key] = (time.monotonic(), content)
    return Response(
        content=content,
        media_type="application/rss+xml; charset=utf-8",
        headers={"Cache-Control": "public, max-age=60"},
    )


async def sync_feed_episodes(
    feed: db.Feed, *, queue_recent: bool = False, autodl: bool = False,
    queue_count: int | None = None, raw: bytes | None = None,
) -> list[db.Episode]:
    if raw is None:
        raw = await fetch_feed_bytes(feed.upstream_url)
    parsed = parse_feed(raw, href=feed.upstream_url)
    title = parsed.feed.get("title") or feed.title or feed.slug
    if title != feed.title:
        db.update_feed_title(feed.id, title)
        feed = db.get_feed(feed.id) or feed
    art = _feed_artwork(parsed)
    if art and not (feed.artwork_url or "").strip():
        db.update_feed_artwork(feed.id, art)

    channel_desc = " ".join(str(parsed.feed.get("description") or "").split())
    channel_author = str(
        parsed.feed.get("author") or parsed.feed.get("publisher") or ""
    ).strip()
    if channel_desc != (feed.description or "") or channel_author != (feed.author or ""):
        db.update_feed_channel(
            feed.id,
            description=db.clip_description(channel_desc),
            author=channel_author[:500],
        )
        feed = db.get_feed(feed.id) or feed

    from .ptranscript import parse_transcript_tags
    from .chapters import chapters_url_for_entry, parse_chapters_tags

    try:
        tmap = parse_transcript_tags(raw)
    except Exception:
        tmap = {}
    try:
        cmap = parse_chapters_tags(raw)
    except Exception:
        cmap = {}
    items: list[dict] = []
    for entry in parsed.entries:
        enclosure = entry_enclosure(entry)
        if not enclosure:
            continue
        turl, ttype = transcript_for_entry(entry, enclosure, tmap)
        summary = getattr(entry, "summary", None) or getattr(entry, "description", None) or ""
        items.append(
            {
                "guid": entry_guid(entry, enclosure),
                "title": str(getattr(entry, "title", None) or "Episode"),
                "enclosure_url": enclosure,
                "pub_date": entry_pub_date(entry),
                "transcript_url": turl,
                "transcript_type": ttype,
                "chapters_url": chapters_url_for_entry(entry, enclosure, cmap),
                "description": str(summary),
            }
        )
    existing_guids = {e.guid for e in db.list_episodes(feed.id)}
    episodes = db.upsert_episodes_batch(feed.id, items)

    fs = db.get_feed_settings(feed)
    # Per-show toggle is the single auto-prepare control.
    auto_on = bool(fs.get("auto_download", True))
    if queue_recent and episodes:
        # Explicit caller request to queue newest episodes.
        count = queue_count if queue_count is not None else db.runtime_int("process_recent", minimum=1, maximum=20)
        for ep in episodes[: max(1, count)]:
            fresh = db.get_episode(ep.id)
            if fresh and fresh.status in {"pending", "error"} and not db.served_audio_path(fresh):
                await enqueue_episode(fresh.id)
    elif autodl and auto_on and existing_guids and episodes:
        # Only auto-download genuinely NEW episodes posted after the show was added.
        # Already-existing episodes stay Unprocessed until the user clicks Prepare.
        new_eps = [ep for ep in episodes if ep.guid not in existing_guids]
        count = queue_count if queue_count is not None else max(1, len(new_eps))
        for ep in new_eps[: max(1, count)]:
            fresh = db.get_episode(ep.id)
            if fresh and fresh.status in {"pending", "error"} and not db.served_audio_path(fresh):
                await enqueue_episode(fresh.id)
    return episodes


async def get_or_create_feed(upstream_url: str, artwork: str = "") -> db.Feed:
    existing = db.get_feed_by_upstream(upstream_url)
    if existing:
        if artwork and not existing.artwork_url:
            db.update_feed_artwork(existing.id, artwork)
            existing = db.get_feed(existing.id) or existing
        return existing
    title = ""
    art = artwork
    try:
        raw = await fetch_feed_bytes(upstream_url)
        parsed = parse_feed(raw, href=upstream_url)
        title = str(parsed.feed.get("title") or "")
        art = art or _feed_artwork(parsed)
    except Exception as exc:
        logger.warning("Could not prefetch feed title: %s", exc)
    slug = slug_for_upstream(upstream_url, title)
    feed = db.create_feed(slug=slug, upstream_url=upstream_url, title=title)
    if art:
        db.update_feed_artwork(feed.id, art)
        feed = db.get_feed(feed.id) or feed
    # Import existing episodes (metadata only) without auto-downloading them.
    # The user can click Prepare on any existing episode; genuinely new episodes
    # posted from this point forward will auto-process on subsequent polls.
    try:
        await sync_feed_episodes(feed, queue_recent=False, autodl=False)
    except Exception:
        logger.exception("Initial sync failed for %s", upstream_url)
    return feed


async def _poll_loop() -> None:
    """Background RSS check: metadata only (kilobytes). Audio downloads only
    for the newest unprepared episode per show with auto-download on."""
    await asyncio.sleep(10)
    while True:
        try:
            g = db.get_global_settings()
            try:
                interval = max(5, int(g.get("poll_minutes") or 30)) * 60
            except ValueError:
                interval = 30 * 60
            for feed in db.list_feeds():
                try:
                    await sync_feed_episodes(feed, queue_recent=False, autodl=True)
                except Exception:
                    logger.exception("Poll failed for %s", feed.slug)
            if not get_funnel_status().active:
                await _ensure_funnel_bg()
            try:
                from .retain import run_janitor

                run_janitor()
            except Exception:
                logger.exception("Janitor failed")
        except Exception:
            logger.exception("Poll loop error")
        await asyncio.sleep(interval)


# --- Auth (family password for direct/LAN access; Cloudflare Access sits in front remotely) ---
#
# Default-deny: every route checks _authed except the explicit public
# allowlist (player feed XML + audio + login page). Podcast apps can't log
# in, so /feeds/*.xml and /audio/* stay open by design.

_login_attempts: dict[str, list[float]] = {}


def _login_allowed(ip: str) -> bool:
    import time

    now = time.monotonic()
    hits = [t for t in _login_attempts.get(ip, []) if now - t < 600]
    _login_attempts[ip] = hits
    return len(hits) < 5


def _login_failed(ip: str) -> None:
    import time

    _login_attempts.setdefault(ip, []).append(time.monotonic())


def _cookie_secure(request: Request) -> bool:
    """Secure cookie over https (tunnel) without breaking LAN-http login."""
    if request.url.scheme == "https":
        return True
    return (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip() == "https"


def _authed(request: Request) -> bool:
    if not get_app_password():
        return True
    tok = request.cookies.get("podaddeduct_auth", "")
    want = hashlib.sha256(get_app_password().encode()).hexdigest()
    return hmac.compare_digest(tok, want)


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "login.html", {"error": ""})


@app.post("/login")
async def login(request: Request, password: str = Form("")) -> RedirectResponse:
    ip = request.client.host if request.client else "?"
    if not _login_allowed(ip):
        return templates.TemplateResponse(
            request, "login.html",
            {"error": "Too many tries — wait a few minutes."}, status_code=429,
        )
    if get_app_password() and hmac.compare_digest(password, get_app_password()):
        _login_attempts.pop(ip, None)
        resp = RedirectResponse("/", status_code=303)
        resp.set_cookie(
            "podaddeduct_auth",
            hashlib.sha256(get_app_password().encode()).hexdigest(),
            httponly=True,
            samesite="lax",
            secure=_cookie_secure(request),
        )
        return resp
    _login_failed(ip)
    return templates.TemplateResponse(request, "login.html", {"error": "Wrong password."})


# --- Pages ---

@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    feeds = db.list_feeds()
    cards = []
    for f in feeds:
        stats_card = db.feed_card_stats(f.id)
        cards.append(
            {
                "feed": f,
                "settings": db.get_feed_settings(f),
                "total": stats_card["total"],
                "ready": stats_card["ready"],
                "working": stats_card["working"],
                "latest": stats_card["latest"],
            }
        )
    stats = db.storage_stats()
    base = overcast_base(request)
    token = get_feed_token()
    for c in cards:
        c["overcast_url"] = f"{base}/f/{token}/feeds/{c['feed'].slug}.xml"
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "public_base": base,
            "feed_token": token,
            "funnel": get_funnel_status(),
            "cards": cards,
            "storage": stats,
            "storage_pct": round(100 * stats["bytes"] / max(1, stats["limit_bytes"]), 1),
            "queue": get_queue_details(),
        },
    )


@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request) -> HTMLResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    stats = db.storage_stats()
    eff = {
        "public_base_url": configured_public_base(),
        "process_recent": db.runtime_int("process_recent", minimum=1, maximum=20),
        "feed_item_limit": db.runtime_int("feed_item_limit", minimum=0, maximum=5000),
        "min_ad_seconds": db.runtime_float("min_ad_seconds", minimum=1.0, maximum=300.0),
        "silence_snap_window": db.runtime_float("silence_snap_window", minimum=0.0, maximum=10.0),
        "delete_original_after_cut": db.runtime_bool("delete_original_after_cut"),
        "include_back_catalog": db.runtime_bool("include_back_catalog"),
        "gemini_model": db.runtime_str("gemini_model") or settings.gemini_model,
        "gemini_thinking_level": db.runtime_str("gemini_thinking_level") or settings.gemini_thinking_level,
        "gemini_service_tier": db.runtime_str("gemini_service_tier") or settings.gemini_service_tier,
        "gemini_escalation_model": db.runtime_str("gemini_escalation_model") or settings.gemini_escalation_model,
        "crossfade_ms": db.runtime_float("crossfade_ms", minimum=0.0, maximum=1000.0),
        "audio_format": db.runtime_str("audio_format") or settings.audio_format,
        "audio_bitrate": db.runtime_str("audio_bitrate") or settings.audio_bitrate,
        "loudnorm_enabled": db.runtime_bool("loudnorm_enabled"),
        "loudnorm_mode": db.runtime_str("loudnorm_mode") or settings.loudnorm_mode,
        "target_lufs": db.runtime_float("target_lufs", minimum=-30.0, maximum=-5.0) or settings.target_lufs,
        "stt_python": db.runtime_str("stt_python"),
        "stt_sidecar": db.runtime_str("stt_sidecar"),
        "stt_model": db.runtime_str("stt_model"),
    }
    from .decode import vaapi_available

    return templates.TemplateResponse(
        request,
        "settings.html",
        {
            "public_base": overcast_base(request),
            "feed_token": get_feed_token(),
            "funnel": get_funnel_status(),
            "storage": stats,
            "storage_pct": round(100 * stats["bytes"] / max(1, stats["limit_bytes"]), 1),
            "global_settings": db.get_global_settings(),
            "effective": eff,
            "gemini": gemini_key_status(),
            "groq": groq_key_status(),
            "webhook": webhook_url_status(),
            "vaapi": vaapi_available(),
            "password_set": bool(get_app_password()),
            "password_source": password_source(),
            "app_version": APP_VERSION,
            "saved": request.query_params.get("saved"),
            "reprocess_n": request.query_params.get("n"),
            "settings_error": request.query_params.get("err"),
        },
    )


@app.get("/api/search")
async def api_search(request: Request, q: str = "") -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    from .search import search_podcasts

    try:
        results = await search_podcasts(q)
    except Exception as exc:
        raise HTTPException(502, f"Search failed: {exc}") from exc
    return JSONResponse({"results": results})


@app.get("/api/storage")
async def api_storage(request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    stats = db.storage_stats()
    return JSONResponse(stats)


@app.get("/api/health")
async def api_health(request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    from .process import queue_depth, worker_state
    from .stt import backend_status

    stt = backend_status()
    try:
        from .decode import vaapi_available

        vaapi = vaapi_available()
    except Exception:
        vaapi = False
    try:
        usage = shutil.disk_usage(settings.data_dir)
        disk = {"total": usage.total, "free": usage.free}
    except OSError:
        disk = {"total": None, "free": None}
    return JSONResponse({
        "ok": bool(stt["ok"]),
        "stt": stt,
        "vaapi": vaapi,
        "funnel": get_funnel_status().to_dict(),
        "queue_depth": queue_depth(),
        "worker": worker_state(),
        "disk": disk,
    })


@app.get("/api/queue")
async def api_queue(request: Request) -> JSONResponse:
    """Live processing queue + current job for the status card."""
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    return JSONResponse(get_queue_details())


@app.get("/api/episodes/{episode_id}/status")
async def api_episode_status(episode_id: int, request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "Episode not found")
    ranges = db.get_ad_ranges(ep)
    saved = round(sum(max(0.0, r["end"] - r["start"]) for r in ranges), 1) if ranges else 0.0
    from .process import describe_job, queue_position, worker_state

    st = worker_state()
    job_text = ""
    queue_pos = queue_position(episode_id)
    cur = st.get("current") or {}
    stage = cur.get("stage") if cur.get("episode_id") == episode_id else ""
    detail = cur.get("detail", "") if cur.get("episode_id") == episode_id else ""
    done = cur.get("done") if cur.get("episode_id") == episode_id else None
    total = cur.get("total") if cur.get("episode_id") == episode_id else None
    elapsed = round(cur.get("elapsed", 0) or 0, 1) if cur.get("episode_id") == episode_id else 0
    if cur.get("episode_id") == episode_id:
        job_text = describe_job(cur)
        queue_pos = None
    elif queue_pos is not None:
        job_text = f"#{queue_pos} in line"
    return JSONResponse(
        {
            "status": ep.status,
            "has_audio": bool(db.served_audio_path(ep)),
            "has_clean": bool(ep.clean_audio_path and Path(ep.clean_audio_path).exists()),
            "ads": len(ranges),
            "saved_seconds": saved,
            "error": ep.error,
            "job_text": job_text,
            "queue_position": queue_pos,
            "stage": stage,
            "detail": detail,
            "done": done,
            "total": total,
            "elapsed_s": elapsed,
        }
    )


@app.post("/settings/gemini-key")
async def save_gemini_key(
    request: Request,
    gemini_api_key: str = Form(""),
    clear: str = Form(""),
) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    if clear:
        set_gemini_api_key(None)
    else:
        set_gemini_api_key(gemini_api_key)
    ref = request.headers.get("referer") or "/"
    if "/episodes/" in ref:
        sep = "&" if "?" in ref else "?"
        return RedirectResponse(f"{ref}{sep}key_saved=1", status_code=303)
    from urllib.parse import urlparse as _urlparse2

    if _urlparse2(ref).path.startswith("/settings"):
        return RedirectResponse("/settings?saved=gemini", status_code=303)
    return RedirectResponse("/?saved=gemini", status_code=303)


@app.post("/settings/zen-key")
async def save_zen_key_removed(request: Request) -> RedirectResponse:
    """OpenCode/Zen removed — redirect so old bookmarks don't 404."""
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    return RedirectResponse("/settings?saved=settings", status_code=303)


@app.post("/settings/groq-key")
async def save_groq_key(
    request: Request,
    groq_api_key: str = Form(""),
    clear: str = Form(""),
) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    if clear:
        set_groq_api_key(None)
    else:
        set_groq_api_key(groq_api_key)
    return RedirectResponse("/settings?saved=groq", status_code=303)


@app.post("/settings/webhook")
async def save_webhook_url(
    request: Request,
    webhook_url: str = Form(""),
    clear: str = Form(""),
) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    if clear:
        set_webhook_url(None)
        return RedirectResponse("/settings?saved=webhook-off", status_code=303)
    cleaned = webhook_url.strip()
    if cleaned and not cleaned.startswith(("http://", "https://")):
        from urllib.parse import quote as _quote_wh

        return RedirectResponse(
            "/settings?err=" + _quote_wh("Webhook URL must start with http:// or https://."),
            status_code=303,
        )
    set_webhook_url(cleaned or None)
    return RedirectResponse("/settings?saved=" + ("webhook" if cleaned else "webhook-off"), status_code=303)


@app.post("/api/webhook-test")
async def api_webhook_test(request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    url = str((body or {}).get("url") or "").strip() or None
    ok, detail = await asyncio.to_thread(send_test_webhook, url)
    return JSONResponse({"ok": ok, "detail": detail, "error": None if ok else detail})


@app.get("/api/gemini-status")
async def api_gemini_status(request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    return JSONResponse(gemini_key_status())


@app.post("/feeds")
async def add_feed(request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    form = await request.form()
    raw = str(form.get("upstream_url") or form.get("feed_url") or form.get("url") or "").strip()
    artwork = str(form.get("artwork") or "").strip()
    if not raw or not raw.startswith(("http://", "https://")):
        raise HTTPException(400, "That doesn't look like a podcast link.")
    feed = await get_or_create_feed(raw, artwork=artwork)
    return RedirectResponse(f"/shows/{feed.slug}", status_code=303)


@app.post("/settings/global")
async def save_global_settings(request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    form = await request.form()
    updates: dict[str, str] = {}
    errors: list[str] = []

    def num(key: str, *, minimum: float, maximum: float) -> None:
        raw = form.get(key)
        if raw in (None, ""):
            return
        try:
            val = float(str(raw))
        except ValueError:
            errors.append(f"{key} must be a number.")
            return
        if not (minimum <= val <= maximum):
            errors.append(f"{key} must be between {minimum:g} and {maximum:g}.")
            return
        updates[key] = str(raw)

    for k in ("max_cache_gb", "keep_last_n", "delete_after_days", "poll_minutes",
              "process_recent", "feed_item_limit", "min_ad_seconds",
              "silence_snap_window", "crossfade_ms", "target_lufs"):
        if k == "target_lufs":
            num(k, minimum=-30.0, maximum=-5.0)
        elif k == "crossfade_ms":
            num(k, minimum=0.0, maximum=1000.0)
        elif k == "feed_item_limit":
            num(k, minimum=0, maximum=5000)
        else:
            num(k, minimum=0.1 if k in {"max_cache_gb", "min_ad_seconds", "silence_snap_window"} else 1,
                maximum=1440 if k == "poll_minutes" else 365 if k == "delete_after_days" else 50)

    for k in ("gemini_model", "gemini_thinking_level", "gemini_service_tier", "loudnorm_mode",
              "stt_python", "stt_sidecar", "stt_model"):
        raw = form.get(k)
        if raw not in (None, ""):
            updates[k] = str(raw).strip()

    clear_keys: list[str] = []
    if "gemini_escalation_model" in form:
        raw_esc = str(form.get("gemini_escalation_model") or "").strip()
        if raw_esc == "":
            clear_keys.append("gemini_escalation_model")
        else:
            updates["gemini_escalation_model"] = raw_esc

    raw_fmt = form.get("audio_format")
    clear_cache = False
    if raw_fmt not in (None, ""):
        fmt = str(raw_fmt).strip().lower()
        if fmt not in {"m4a", "mp3"}:
            errors.append("audio_format must be m4a or mp3.")
        else:
            updates["audio_format"] = fmt
            clear_cache = True

    raw_br = form.get("audio_bitrate")
    if raw_br not in (None, ""):
        br = str(raw_br).strip().lower()
        if br not in {"48k", "64k", "96k", "128k"}:
            errors.append("audio_bitrate must be one of 48k, 64k, 96k, 128k.")
        else:
            updates["audio_bitrate"] = br

    raw_base = str(form.get("public_base_url") or "").strip().rstrip("/")
    if raw_base:
        import ipaddress as _ipaddress

        from urllib.parse import urlparse as _urlparse

        parts = _urlparse(raw_base if "://" in raw_base else f"https://{raw_base}")
        host = (parts.hostname or "").strip().lower()
        # Overcast fetches from its own servers: only a public https domain
        # works. Literal IPs, LAN names, and plain http are rejected with
        # a plain-language error instead of failing mysteriously later.
        is_ip = True
        try:
            _ipaddress.ip_address(host)
        except ValueError:
            is_ip = False
        if (
            not host
            or host in {"localhost"}
            or host.endswith(".local")
            or is_ip
            or (parts.scheme and parts.scheme != "https")
        ):
            errors.append("Public address must be a public https:// domain (for Overcast). LAN IPs don't work there.")
        else:
            updates["public_base_url"] = f"https://{host}" + (
                f":{parts.port}" if parts.port not in (None, 443) else ""
            )
    elif form.get("public_base_url") == "":
        updates["public_base_url"] = ""

    if "delete_original_after_cut" in form:
        updates["delete_original_after_cut"] = "true" if str(form.get("delete_original_after_cut")).lower() in {"1", "on", "true"} else "false"
    elif form.get("settings_form") and "delete_original_present" in form:
        updates["delete_original_after_cut"] = "false"

    if "loudnorm_enabled" in form:
        updates["loudnorm_enabled"] = "true" if str(form.get("loudnorm_enabled")).lower() in {"1", "on", "true"} else "false"
    elif form.get("settings_form") and "loudnorm_present" in form:
        updates["loudnorm_enabled"] = "false"

    if "include_back_catalog" in form:
        updates["include_back_catalog"] = "true" if str(form.get("include_back_catalog")).lower() in {"1", "on", "true"} else "false"
        clear_cache = True
    elif form.get("settings_form") and "include_back_catalog_present" in form:
        updates["include_back_catalog"] = "false"
        clear_cache = True

    if clear_keys:
        db.clear_global_settings(clear_keys)
    if updates:
        if "feed_item_limit" in updates:
            clear_cache = True
        db.set_global_settings(updates)
    if clear_cache:
        _feed_cache.clear()
    from urllib.parse import quote as _quote

    dest = "/settings?saved=settings"
    if errors:
        dest += "&err=" + _quote("; ".join(errors))
    return RedirectResponse(dest, status_code=303)


@app.post("/settings/password")
async def save_app_password(request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    form = await request.form()
    current = str(form.get("current") or "")
    new = str(form.get("new") or "")
    confirm = str(form.get("confirm") or "")
    existing = get_app_password()
    from urllib.parse import quote as _quote2

    if existing and not hmac.compare_digest(current, existing):
        return RedirectResponse("/settings?err=" + _quote2("Current password didn't match."), status_code=303)
    if new != confirm:
        return RedirectResponse("/settings?err=" + _quote2("New passwords didn't match."), status_code=303)
    set_app_password(new)
    if not new:
        resp = RedirectResponse("/settings?saved=password-off", status_code=303)
        resp.delete_cookie("podaddeduct_auth")
        return resp
    return RedirectResponse("/settings?saved=password", status_code=303)


@app.post("/settings/rotate-token")
async def rotate_token_route(request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    new_token = rotate_feed_token()
    _feed_cache.clear()
    await asyncio.to_thread(ensure_funnel, token=new_token, port=settings.port)
    return RedirectResponse("/settings?saved=token", status_code=303)


@app.post("/settings/funnel-connect")
async def funnel_connect_route(request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    st = await asyncio.to_thread(ensure_funnel, token=get_feed_token(), port=settings.port)
    if st.active:
        _feed_cache.clear()
    ref = request.headers.get("referer") or "/settings"
    from urllib.parse import urlparse as _up
    dest_path = _up(ref).path or "/settings"
    if dest_path not in {"/", "/settings"} and not dest_path.startswith("/shows/"):
        dest_path = "/settings"
    return RedirectResponse(dest_path + ("?saved=funnel" if st.active else ""), status_code=303)


@app.post("/api/gemini-test")
async def api_gemini_test(request: Request) -> JSONResponse:
    """Test Gemini ad detection with the configured key/model via google-genai."""
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    import time

    try:
        body = await request.json()
    except Exception:
        body = {}
    model = str((body or {}).get("model") or db.runtime_str("gemini_model") or settings.gemini_model).strip()
    tier = (db.runtime_str("gemini_service_tier") or settings.gemini_service_tier).strip().lower()
    from .secrets import get_gemini_api_key

    key = get_gemini_api_key()
    if not key:
        return JSONResponse({"ok": False, "provider": "gemini", "model": model, "error": "No Gemini API key configured."})
    t0 = time.monotonic()
    try:
        from google import genai
        from google.genai import types
        from .detectors.gemini_hydrogen import _supports_temperature

        client = genai.Client(api_key=key)
        cfg_kw: dict = {}
        if _supports_temperature(model):
            cfg_kw["temperature"] = 0.0
        if tier and tier != "standard":
            cfg_kw["service_tier"] = tier
        resp = client.models.generate_content(
            model=model,
            contents="Reply OK",
            config=types.GenerateContentConfig(**cfg_kw),
        )
        ms = int(round((time.monotonic() - t0) * 1000))
        return JSONResponse({"ok": True, "provider": "gemini", "tier": tier, "model": model, "ms": ms, "text": (resp.text or "").strip()[:40]})
    except Exception as exc:
        return JSONResponse({"ok": False, "provider": "gemini", "model": model, "error": str(exc)[:300]})


@app.get("/f/{token}/feeds/{slug}.xml")
async def token_feed_xml(token: str, slug: str, request: Request) -> Response:
    if not _valid_feed_token(token):
        raise HTTPException(404, "Not found")
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    return await render_feed_response(feed, request, feed_token=token)


@app.get("/feeds/{slug}.xml")
async def feed_xml(slug: str, request: Request) -> Response:
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    return await render_feed_response(feed, request)


SHOW_PAGE_SIZE = 50


def _is_new_episode(ep: db.Episode, latest_id: int | None, now: float) -> bool:
    """Only mark an unprocessed episode as 'New' if it is genuinely recent."""
    if not ep.pub_ts:
        return False
    age = now - float(ep.pub_ts)
    if age <= 48 * 3600:
        return True
    if latest_id is not None and ep.id == latest_id and age <= 7 * 86400:
        return True
    return False


def _show_page(feed: db.Feed, request: Request) -> HTMLResponse:
    try:
        page = max(1, int(request.query_params.get("page") or 1))
    except ValueError:
        page = 1
    status_filter = (request.query_params.get("status") or "all").strip().lower()
    if status_filter not in {"all", "ready", "pending"}:
        status_filter = "all"
    total = db.count_episodes(feed.id, status_filter=status_filter)
    total_pages = max(1, (total + SHOW_PAGE_SIZE - 1) // SHOW_PAGE_SIZE)
    page = min(page, total_pages)
    offset = (page - 1) * SHOW_PAGE_SIZE
    episodes = db.list_episodes_page(
        feed.id, offset=offset, limit=SHOW_PAGE_SIZE, status_filter=status_filter
    )
    latest_eps = db.list_episodes_page(feed.id, offset=0, limit=1, status_filter="all")
    latest_id = latest_eps[0].id if latest_eps else None
    now = time.time()
    rows = []
    for e in episodes:
        ranges = db.get_ad_ranges(e)
        saved = round(sum(max(0.0, r["end"] - r["start"]) for r in ranges), 1) if ranges else 0.0
        remaining = None
        if e.duration_seconds and saved:
            remaining = max(0.0, float(e.duration_seconds) - saved)
        rows.append(
            {
                "ep": e,
                "ads": len(ranges),
                "saved": saved,
                "remaining": remaining,
                "is_new": _is_new_episode(e, latest_id, now),
            }
        )
    return templates.TemplateResponse(
        request,
        "feed.html",
        {
            "feed": feed,
            "feed_settings": db.get_feed_settings(feed),
            "keep_last_raw": db.feed_keep_last_raw(feed),
            "keep_last_global": db.global_keep_last(),
            "include_back_catalog_raw": db.feed_back_catalog_raw(feed),
            "include_back_catalog_global": db.global_include_back_catalog(),
            "episodes": episodes,
            "rows": rows,
            "total_episodes": total,
            "page": page,
            "total_pages": total_pages,
            "status_filter": status_filter,
            "page_size": SHOW_PAGE_SIZE,
            "public_base": overcast_base(request),
            "player_url": f"{overcast_base(request)}/f/{get_feed_token()}/feeds/{feed.slug}.xml",
            "local_feed_url": f"{public_base(request)}/feeds/{feed.slug}.xml",
            "funnel": get_funnel_status(),
            "queue": get_queue_details(),
        },
    )


@app.get("/shows/{slug}", response_class=HTMLResponse)
async def show_page(slug: str, request: Request) -> HTMLResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)  # type: ignore[return-value]
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    return _show_page(feed, request)


@app.get("/feeds/{slug}", response_class=HTMLResponse)
async def feed_status(slug: str, request: Request) -> HTMLResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)  # type: ignore[return-value]
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    return _show_page(feed, request)


@app.post("/shows/{slug}/settings")
async def save_show_settings(slug: str, request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    form = await request.form()
    updates: dict = {}
    if "auto_download" in form:
        updates["auto_download"] = str(form.get("auto_download")).lower() in {"1", "on", "true"}
    elif form.get("settings_form"):
        updates["auto_download"] = False
    if "loudnorm" in form:
        updates["loudnorm"] = str(form.get("loudnorm")).lower() in {"1", "on", "true"}
    elif form.get("settings_form") and "loudnorm_present" in form:
        updates["loudnorm"] = False
    if form.get("keep_last") in (None, ""):
        # Empty = inherit the global number.
        updates["keep_last"] = None
    else:
        try:
            updates["keep_last"] = max(1, min(50, int(str(form.get("keep_last")))))
        except ValueError:
            pass
    if "include_back_catalog" in form:
        bc_val = str(form.get("include_back_catalog") or "").strip().lower()
        if bc_val in {"", "inherit"}:
            updates["include_back_catalog"] = None
        elif bc_val in {"1", "true", "on", "yes"}:
            updates["include_back_catalog"] = True
        elif bc_val in {"0", "false", "off", "no"}:
            updates["include_back_catalog"] = False
    if updates:
        db.update_feed_settings(feed.id, updates)
        _feed_cache.clear()
        from .retain import run_janitor

        try:
            run_janitor()
        except Exception:
            pass
    return RedirectResponse(f"/shows/{slug}?saved=1", status_code=303)


@app.post("/shows/{slug}/prepare")
async def prepare_next(slug: str, request: Request) -> RedirectResponse:
    """Queue the next few unprepared episodes, newest first (couch taps)."""
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    form = await request.form()
    try:
        n = max(1, min(20, int(str(form.get("n") or 5))))
    except ValueError:
        n = 5
    queued = 0
    for ep in db.list_episodes(feed.id):
        if queued >= n:
            break
        fresh = db.get_episode(ep.id)
        if not fresh or db.served_audio_path(fresh):
            continue
        if fresh.status not in {"pending", "error"}:
            continue
        if await enqueue_episode(ep.id):
            queued += 1
    return RedirectResponse(f"/shows/{slug}?queued={queued}", status_code=303)


@app.post("/shows/{slug}/reprocess-all")
async def reprocess_show(slug: str, request: Request) -> RedirectResponse:
    """Re-queue Ready episodes of a show for ad re-detection (keeps transcripts)."""
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    queued = 0
    for ep in db.list_episodes(feed.id):
        if ep.status not in {"ready", "manual"}:
            continue
        if await enqueue_episode(ep.id, reseed=True):
            queued += 1
    return RedirectResponse(f"/shows/{slug}?queued={queued}&reprocess=1", status_code=303)


@app.post("/settings/reprocess-all")
async def reprocess_all_settings(request: Request) -> RedirectResponse:
    """Re-queue every non-dismissed episode across every show for ad re-detection."""
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    queued = 0
    for feed in db.list_feeds():
        for ep in db.list_episodes(feed.id):
            if ep.status == "dismissed":
                continue
            if await enqueue_episode(ep.id, reseed=True):
                queued += 1
    return RedirectResponse(f"/settings?saved=reprocess&n={queued}", status_code=303)


@app.post("/shows/{slug}/refresh")
async def refresh_show(slug: str, request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    try:
        await sync_feed_episodes(feed, queue_recent=False, autodl=True)
    except Exception as exc:
        raise HTTPException(502, f"Couldn't reach the publisher's feed: {exc}") from exc
    return RedirectResponse(f"/shows/{slug}", status_code=303)


@app.post("/shows/{slug}/delete")
async def delete_show(slug: str, request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    db.delete_feed(feed.id)
    return RedirectResponse("/", status_code=303)


@app.get("/episodes/{episode_id}")
async def episode_page(episode_id: int, request: Request) -> HTMLResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)  # type: ignore[return-value]
    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "Episode not found")
    feed = db.get_feed(ep.feed_id)
    ranges = db.get_ad_ranges(ep)
    saved = round(sum(max(0.0, r["end"] - r["start"]) for r in ranges), 1)
    remaining = None
    if ep.duration_seconds is not None:
        remaining = max(0.0, float(ep.duration_seconds) - saved)
    # Refuse to celebrate huge "skipped" when cut was refused or remaining is tiny.
    unsafe_skip = bool(
        ep.status == "error"
        and ep.error
        and ("not cutting" in (ep.error or "").lower() or "original kept" in (ep.error or "").lower())
    )
    detection_note = None
    err = ep.error or ""
    if err.lower().startswith("detected via"):
        detection_note = err
        err_for_friendly = None
    else:
        err_for_friendly = ep.error
    transcript_source = None
    try:
        from .stt import load_transcript, transcript_path_for

        cached = load_transcript(transcript_path_for(ep.id))
        if cached:
            transcript_source = cached.get("source") or "local"
    except Exception:
        transcript_source = None
    latest_eps = db.list_episodes_page(ep.feed_id, offset=0, limit=1, status_filter="all")
    latest_id = latest_eps[0].id if latest_eps else None
    is_new = _is_new_episode(ep, latest_id, time.time())
    return templates.TemplateResponse(
        request,
        "episode.html",
        {
            "episode": ep,
            "is_new": is_new,
            "feed": feed,
            "ranges": ranges,
            "ranges_text": "\n".join(f"{r['start']}-{r['end']}" for r in ranges),
            "saved_seconds": saved,
            "remaining_seconds": remaining,
            "unsafe_skip": unsafe_skip,
            "detection_note": detection_note,
            "public_base": public_base(request),
            "gemini": gemini_key_status(),
            "gemini_model": db.runtime_str("gemini_model") or "gemini-3.5-flash-lite",
            "key_saved": request.query_params.get("key_saved"),
            "has_clean": db.has_clean_audio(ep),
            "has_audio": bool(db.served_audio_path(ep)),
            "friendly_error": friendly_error(err_for_friendly),
            "transcript_source": transcript_source,
        },
    )


@app.post("/episodes/{episode_id}/recheck")
async def recheck_episode(episode_id: int, request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "Episode not found")
    await enqueue_episode(episode_id, reseed=True)
    from urllib.parse import urlparse as _urlparse

    path = _urlparse(request.headers.get("referer") or "").path
    if path.startswith("/shows/"):
        return RedirectResponse(path, status_code=303)
    return RedirectResponse(f"/episodes/{episode_id}", status_code=303)


@app.post("/episodes/{episode_id}/reseed")
async def reseed_episode(episode_id: int, request: Request) -> RedirectResponse:
    return await recheck_episode(episode_id, request)


@app.post("/episodes/{episode_id}/delete")
async def delete_episode_route(episode_id: int, request: Request) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    from .retain import dismiss_episode

    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "Episode not found")
    feed = db.get_feed(ep.feed_id)
    dismiss_episode(episode_id)
    _feed_cache.clear()
    from urllib.parse import urlparse as _urlparse

    path = _urlparse(request.headers.get("referer") or "").path
    if path.startswith("/shows/"):
        return RedirectResponse(path, status_code=303)
    if feed:
        return RedirectResponse(f"/shows/{feed.slug}", status_code=303)
    return RedirectResponse("/", status_code=303)


@app.post("/episodes/{episode_id}/ranges")
async def save_ranges(
    episode_id: int,
    request: Request,
    ranges_text: str = Form(""),
) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    from .process import apply_manual_ranges

    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "Episode not found")
    parsed: list[dict[str, float]] = []
    for line in ranges_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.replace(",", " ")
        if "-" in line:
            a, b = line.split("-", 1)
        else:
            parts = line.split()
            if len(parts) != 2:
                raise HTTPException(400, f"Couldn't read this line: {line} (use 12.5-34.0)")
            a, b = parts
        try:
            start, end = float(a), float(b)
        except ValueError:
            raise HTTPException(400, f"Couldn't read this line: {line} (use 12.5-34.0)") from None
        if end <= start:
            raise HTTPException(400, f"End must be after start: {line}")
        parsed.append({"start": start, "end": end})
    try:
        await apply_manual_ranges(episode_id, parsed)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return RedirectResponse(f"/episodes/{episode_id}", status_code=303)


async def _serve_episode_audio(episode_id: int, request: Request) -> Response:
    """Serve cleaned audio strictly — never fall back to raw ad-filled publisher audio.

    - HEAD: report cleaned file headers if ready, else 503 Retry-After: 45.
    - GET when ready: serve cleaned MP3 (206 Range requests via FileResponse).
    - GET when not ready: queue at priority=True and return 503 Retry-After: 45
      so Overcast retries cleanly once processing finishes.
    """
    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "Episode not found")

    has_clean = bool(ep.clean_audio_path and Path(ep.clean_audio_path).exists())
    served = db.served_audio_path(ep)
    finished = ep.status in {"ready", "manual"}

    from .cut import audio_mime_for_path

    if request.method == "HEAD":
        if served and served.exists() and (has_clean or finished):
            try:
                st = served.stat()
                from email.utils import formatdate

                headers = {
                    "content-type": audio_mime_for_path(served),
                    "content-length": str(st.st_size),
                    "accept-ranges": "bytes",
                    "last-modified": formatdate(st.st_mtime, usegmt=True),
                    "etag": f'W/"pad-{episode_id}-{int(st.st_mtime)}-{st.st_size}"',
                }
                return Response(status_code=200, headers=headers)
            except OSError:
                pass
        return Response(
            status_code=503,
            headers={"Retry-After": "45", "content-type": "text/plain"},
            content="Episode not yet cleaned; retry shortly.",
        )

    if served and (has_clean or finished):
        db.touch_served(episode_id)
        try:
            size = served.stat().st_size
            if size > 0:
                db.update_episode(episode_id, size_bytes=size)
        except OSError:
            pass
        mime = audio_mime_for_path(served)
        ext = served.suffix.lower() or ".mp3"
        return FileResponse(served, media_type=mime, filename=f"{episode_id}{ext}")

    await enqueue_episode(episode_id, priority=True)
    return Response(
        status_code=503,
        headers={"Retry-After": "45", "content-type": "text/plain"},
        content="Episode queued for ad removal; retry shortly.",
    )


def _serve_placeholder_mp3(request: Request) -> Response:
    ph = Path(__file__).parent / "static" / "placeholder.mp3"
    if not ph.exists():
        raise HTTPException(404, "Placeholder audio missing")
    if request.method == "HEAD":
        st = ph.stat()
        return Response(
            status_code=200,
            headers={
                "content-type": "audio/mpeg",
                "content-length": str(st.st_size),
                "accept-ranges": "bytes",
            },
        )
    return FileResponse(ph, media_type="audio/mpeg", filename="placeholder.mp3")


@app.api_route("/f/{token}/placeholder.mp3", methods=["GET", "HEAD"])
async def token_placeholder_mp3(token: str, request: Request) -> Response:
    if not _valid_feed_token(token):
        raise HTTPException(404, "Not found")
    return _serve_placeholder_mp3(request)


@app.api_route("/placeholder.mp3", methods=["GET", "HEAD"])
async def placeholder_mp3(request: Request) -> Response:
    return _serve_placeholder_mp3(request)


@app.api_route("/f/{token}/audio/{episode_id}", methods=["GET", "HEAD"])
async def token_audio(token: str, episode_id: int, request: Request) -> Response:
    if not _valid_feed_token(token):
        raise HTTPException(404, "Not found")
    return await _serve_episode_audio(episode_id, request)


@app.api_route("/audio/{episode_id}", methods=["GET", "HEAD"])
async def audio(episode_id: int, request: Request) -> Response:
    return await _serve_episode_audio(episode_id, request)


@app.get("/chapters/{episode_id}.json")
async def chapters_json(episode_id: int, request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "Episode not found")
    return JSONResponse(build_chapters_json(ep))


@app.get("/export.opml")
async def export_opml(request: Request) -> PlainTextResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)  # type: ignore[return-value]
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<opml version="1.0"><head><title>podaddeduct</title></head><body>',
    ]
    for f in db.list_feeds():
        title = (f.title or f.slug).replace('"', "")
        lines.append(
            f'<outline type="rss" text="{title}" title="{title}" xmlUrl="{f.upstream_url}"/>'
        )
    lines.append("</body></opml>")
    return PlainTextResponse("\n".join(lines), media_type="text/xml")


@app.post("/import-opml")
async def import_opml(request: Request, file: UploadFile) -> RedirectResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)
    import re
    import xml.etree.ElementTree as ET

    body = (await file.read()).decode("utf-8", "ignore")
    urls: list[str] = []
    try:
        root = ET.fromstring(body)
        for el in root.iter("outline"):
            u = el.get("xmlUrl") or el.get("url") or ""
            if u.startswith(("http://", "https://")):
                urls.append(u)
    except ET.ParseError:
        urls = re.findall(r'https?://[^\s"\'<>]+', body)
    for u in urls[:100]:
        try:
            await get_or_create_feed(u)
        except Exception:
            logger.exception("OPML import failed for %s", u)
    return RedirectResponse("/", status_code=303)



# --- Agent / Automation JSON API (LAN-only; blocked over Tailscale Funnel) ---

def _show_dict(feed: db.Feed, request: Request) -> dict:
    stats = db.feed_card_stats(feed.id)
    fs = db.get_feed_settings(feed)
    base = overcast_base(request)
    token = get_feed_token()
    return {
        "id": feed.id,
        "slug": feed.slug,
        "title": feed.title or feed.slug,
        "upstream_url": feed.upstream_url,
        "artwork_url": feed.artwork_url or "",
        "overcast_url": f"{base}/f/{token}/feeds/{feed.slug}.xml",
        "total_episodes": stats["total"],
        "ready_episodes": stats["ready"],
        "working_episodes": stats["working"],
        "auto_download": bool(fs.get("auto_download", True)),
        "loudnorm": bool(fs.get("loudnorm", True)),
    }


def _episode_dict(ep: db.Episode) -> dict:
    ranges = db.get_ad_ranges(ep)
    saved = round(sum(max(0.0, r["end"] - r["start"]) for r in ranges), 1) if ranges else 0.0
    return {
        "id": ep.id,
        "feed_id": ep.feed_id,
        "title": ep.title,
        "pub_date": ep.pub_date,
        "status": ep.status,
        "duration_seconds": ep.duration_seconds,
        "ads_count": len(ranges),
        "saved_seconds": saved,
        "has_clean": db.has_clean_audio(ep),
        "error": ep.error,
    }


@app.get("/api/status")
async def api_status(request: Request) -> JSONResponse:
    """All-in-one status snapshot for agents and automation."""
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    from .stt import backend_status

    stt = backend_status()
    stats = db.storage_stats()
    return JSONResponse(
        {
            "ok": bool(stt["ok"]),
            "stt": stt,
            "funnel": get_funnel_status().to_dict(),
            "queue": get_queue_details(),
            "shows_count": len(db.list_feeds()),
            "storage": {
                "used_gb": round(stats["bytes"] / 1024**3, 2),
                "limit_gb": round(stats["limit_bytes"] / 1024**3, 2),
                "pct": round(100 * stats["bytes"] / max(1, stats["limit_bytes"]), 1),
            },
        }
    )


@app.get("/api/shows")
async def api_list_shows(request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    feeds = db.list_feeds()
    return JSONResponse({"shows": [_show_dict(f, request) for f in feeds]})


@app.post("/api/shows")
async def api_add_show(request: Request) -> JSONResponse:
    """Add a podcast by `name` (Apple Podcasts search) or `url` (RSS URL).

    Body JSON:
      - name: str (optional if url provided)
      - url: str (optional if name provided)
      - process_latest: bool (default False)
      - process_count: int (default 0; overrides process_latest if > 0)
      - auto_download: bool | None (optional per-show override)
    """
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON body.") from None
    if not isinstance(body, dict):
        raise HTTPException(400, "JSON object required.")

    name = str(body.get("name") or "").strip()
    url = str(body.get("url") or body.get("feed_url") or body.get("upstream_url") or "").strip()
    artwork = str(body.get("artwork") or "").strip()

    if not url:
        if not name:
            raise HTTPException(400, "Provide either 'name' or 'url'.")
        from .search import search_podcasts

        matches = await search_podcasts(name, limit=5)
        if not matches:
            raise HTTPException(404, f"No podcast found matching '{name}'.")
        best = matches[0]
        url = str(best["feed_url"]).strip()
        artwork = artwork or str(best.get("artwork") or "").strip()

    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "Feed URL must start with http:// or https://")

    already_existed = db.get_feed_by_upstream(url) is not None
    feed = await get_or_create_feed(url, artwork=artwork)

    if "auto_download" in body and body["auto_download"] is not None:
        db.update_feed_settings(feed.id, {"auto_download": bool(body["auto_download"])})
        feed = db.get_feed(feed.id) or feed

    process_latest = bool(body.get("process_latest", False))
    try:
        process_count = int(body.get("process_count") or 0)
    except (TypeError, ValueError):
        process_count = 0
    if process_latest and process_count <= 0:
        process_count = 1

    queued_ids: list[int] = []
    if process_count > 0:
        for ep in db.list_episodes(feed.id):
            if len(queued_ids) >= min(20, process_count):
                break
            fresh = db.get_episode(ep.id)
            if not fresh or fresh.status not in {"pending", "error"} or db.served_audio_path(fresh):
                continue
            if await enqueue_episode(fresh.id):
                queued_ids.append(fresh.id)

    return JSONResponse(
        {
            "ok": True,
            "already_existed": already_existed,
            "show": _show_dict(feed, request),
            "queued_episode_ids": queued_ids,
        },
        status_code=200 if already_existed else 201,
    )


@app.get("/api/shows/{slug}/episodes")
async def api_show_episodes(
    slug: str,
    request: Request,
    limit: int = 20,
    status: str = "all",
) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    st_filter = status if status in {"all", "ready", "pending"} else "all"
    eps = db.list_episodes_page(feed.id, offset=0, limit=max(1, min(100, limit)), status_filter=st_filter)
    return JSONResponse(
        {
            "show": _show_dict(feed, request),
            "episodes": [_episode_dict(e) for e in eps],
        }
    )


@app.post("/api/shows/{slug}/refresh")
async def api_refresh_show(slug: str, request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    eps = await sync_feed_episodes(feed, queue_recent=False, autodl=True)
    return JSONResponse({"ok": True, "slug": slug, "total_episodes": len(eps)})


@app.post("/api/shows/{slug}/prepare")
async def api_prepare_show(slug: str, request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        n = max(1, min(20, int((body or {}).get("n", 1))))
    except (TypeError, ValueError):
        n = 1
    queued_ids: list[int] = []
    for ep in db.list_episodes(feed.id):
        if len(queued_ids) >= n:
            break
        fresh = db.get_episode(ep.id)
        if not fresh or fresh.status not in {"pending", "error"} or db.served_audio_path(fresh):
            continue
        if await enqueue_episode(fresh.id):
            queued_ids.append(fresh.id)
    return JSONResponse({"ok": True, "slug": slug, "queued_episode_ids": queued_ids})


@app.delete("/api/shows/{slug}")
async def api_delete_show(slug: str, request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    feed = db.get_feed_by_slug(slug)
    if not feed:
        raise HTTPException(404, "Show not found")
    db.delete_feed(feed.id)
    _feed_cache.clear()
    return JSONResponse({"ok": True, "deleted": slug})


@app.post("/api/episodes/{episode_id}/prepare")
async def api_prepare_episode(episode_id: int, request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "Episode not found")
    try:
        body = await request.json()
    except Exception:
        body = {}
    recheck = bool((body or {}).get("recheck", False))
    queued = await enqueue_episode(episode_id, reseed=recheck, priority=True)
    return JSONResponse({"ok": True, "episode_id": episode_id, "queued": queued, "recheck": recheck})


@app.delete("/api/episodes/{episode_id}")
async def api_delete_episode(episode_id: int, request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    from .retain import dismiss_episode

    ep = db.get_episode(episode_id)
    if not ep:
        raise HTTPException(404, "Episode not found")
    updated = dismiss_episode(episode_id)
    _feed_cache.clear()
    return JSONResponse({
        "ok": True,
        "episode_id": episode_id,
        "status": updated.status if updated else "dismissed",
    })



def _fmt_dur(seconds: float) -> str:
    s = max(0, int(round(float(seconds or 0))))
    if s < 60:
        return f"{s}s"
    m, rem = divmod(s, 60)
    if m < 60:
        return f"{m}m {rem:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


@app.get("/stats", response_class=HTMLResponse)
async def stats_page(request: Request) -> HTMLResponse:
    if not _authed(request):
        return RedirectResponse("/login", status_code=303)  # type: ignore[return-value]
    data = db.compute_statistics()
    return templates.TemplateResponse(
        request,
        "stats.html",
        {
            "totals": data["totals"],
            "shows": data["shows"],
            "recent": data["recent"],
            "fmt_dur": _fmt_dur,
        },
    )


@app.get("/api/stats")
async def api_stats(request: Request) -> JSONResponse:
    if not _authed(request):
        raise HTTPException(401, "Sign in first.")
    return JSONResponse(db.compute_statistics())
