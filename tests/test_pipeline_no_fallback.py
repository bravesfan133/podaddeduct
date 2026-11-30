from __future__ import annotations

import json
from pathlib import Path

import pytest

from podaddeduct import db, process
from podaddeduct.config import settings
from podaddeduct.detectors.base import AdSpan, DetectionReport, Segment, Transcript


def _setup(tmp_path: Path, monkeypatch) -> tuple[db.Feed, db.Episode, Path]:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    (tmp_path / "audio").mkdir(exist_ok=True)
    db.init_db()
    feed = db.create_feed(slug="braves", upstream_url="https://example.com/rss", title="Braves")
    ep = db.upsert_episode(
        feed.id,
        guid="ep-1",
        title="Emergency Pod",
        enclosure_url="https://example.com/ep1.mp3",
        pub_date=None,
    )
    raw_mp3 = tmp_path / "audio" / f"{ep.id}.mp3"
    raw_mp3.write_bytes(b"FAKE_MP3")
    return feed, ep, raw_mp3


def test_detect_and_cut_wires_parakeet_gemini_and_cut_and_normalize(tmp_path, monkeypatch):
    _, ep, raw_mp3 = _setup(tmp_path, monkeypatch)

    fake_transcript = Transcript(
        audio_path=str(raw_mp3),
        duration=600.0,
        language="en",
        model="mlx-community/parakeet-tdt-0.6b-v3",
        segments=[
            Segment(id=0, start=0.0, end=20.0, text="Welcome to the show."),
            Segment(id=1, start=100.0, end=145.0, text="This episode is brought to you by Aura Frames."),
            Segment(id=2, start=145.0, end=600.0, text="Now back to baseball."),
        ],
        silence_gaps=[],
        transcribe_seconds=3.2,
        cues_seconds=0.4,
    )

    captured_stt: dict = {}
    captured_det: dict = {}
    captured_cut: dict = {}

    def fake_load_transcript(audio_path, **kwargs):
        captured_stt["audio_path"] = audio_path
        captured_stt.update(kwargs)
        return fake_transcript

    class FakeDetector:
        def __init__(self, **kwargs):
            captured_det.update(kwargs)

        def detect_with_report(self, audio_path, context=None):
            assert context is not None and context.transcript is fake_transcript
            return DetectionReport(
                backend="llm:gemini-3.5-flash-lite:minimal",
                model="gemini-3.5-flash-lite",
                runtime_seconds=2.4,
                spans=[
                    AdSpan(
                        start=100.0,
                        end=145.0,
                        sponsor="Aura Frames",
                        ad_type="host_read",
                        confidence=0.98,
                        reason="Host read for Aura Frames",
                    )
                ],
                inference_seconds=2.4,
                estimated_cost_usd=0.0036,
            )

    def fake_cut_and_normalize(src, ads, dst, **kwargs):
        captured_cut["src"] = src
        captured_cut["ads"] = ads
        captured_cut["dst"] = dst
        captured_cut.update(kwargs)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"CLEAN_MP3")
        return dst

    monkeypatch.setattr(process, "load_or_build_annotated_transcript", fake_load_transcript)
    monkeypatch.setattr(process, "GeminiHydrogenDetector", FakeDetector)
    monkeypatch.setattr(process, "cut_and_normalize", fake_cut_and_normalize)
    monkeypatch.setattr(process, "probe_duration", lambda p: 600.0 if p == raw_mp3 else 555.0)

    process._detect_and_cut(ep.id, raw_mp3)

    assert captured_stt["engine"] == "parakeet"
    assert captured_stt["lightweight_cues"] is True
    assert captured_det["model"] == "gemini-3.5-flash-lite"
    assert captured_det["thinking_level"] == "MINIMAL"
    assert captured_det["service_tier"] == "flex"
    assert captured_det["prompt_format"] == "bare"
    assert captured_cut["loudnorm"] is True
    assert captured_cut["crossfade_ms"] == 150.0
    assert captured_cut["target_i"] == -16.0

    updated = db.get_episode(ep.id)
    assert updated is not None
    assert updated.status == "ready"
    assert updated.duration_seconds == pytest.approx(555.0)
    assert updated.clean_audio_path is not None and Path(updated.clean_audio_path).exists()
    ranges = json.loads(updated.ad_ranges_json or "[]")
    assert len(ranges) == 1
    assert ranges[0]["sponsor"] == "Aura Frames"
    assert ranges[0]["ad_type"] == "host_read"
    assert "Aura Frames" in ranges[0]["snippet"]


def test_detect_and_cut_has_no_silent_fallback_on_gemini_failure(tmp_path, monkeypatch):
    _, ep, raw_mp3 = _setup(tmp_path, monkeypatch)

    fake_transcript = Transcript(
        audio_path=str(raw_mp3),
        duration=600.0,
        language="en",
        model="mlx-community/parakeet-tdt-0.6b-v3",
        segments=[Segment(id=0, start=0.0, end=20.0, text="Hello.")],
        silence_gaps=[],
    )

    class FailingDetector:
        def __init__(self, **kwargs):
            pass

        def detect_with_report(self, audio_path, context=None):
            raise RuntimeError("Gemini API 503 unavailable")

    monkeypatch.setattr(process, "load_or_build_annotated_transcript", lambda *a, **kw: fake_transcript)
    monkeypatch.setattr(process, "GeminiHydrogenDetector", FailingDetector)
    monkeypatch.setattr(process, "probe_duration", lambda _p: 600.0)

    with pytest.raises(RuntimeError, match="Gemini API 503 unavailable"):
        process._detect_and_cut(ep.id, raw_mp3)

    # No clean audio file should have been created as a fallback.
    assert not process.clean_path_for(ep.id).exists()


def test_tailscale_funnel_host_blocks_web_ui_and_allows_token_feeds(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from podaddeduct import secrets
    from podaddeduct.app import app

    feed, _, _ = _setup(tmp_path, monkeypatch)
    token = secrets.get_feed_token()

    with TestClient(app) as client:
        ts_headers = {"host": "nicholass-mac-mini.tail625266.ts.net"}
        # Web UI and admin endpoints MUST be 404 over Tailscale Funnel even with no password.
        assert client.get("/", headers=ts_headers).status_code == 404
        assert client.get("/settings", headers=ts_headers).status_code == 404
        assert client.get(f"/shows/{feed.slug}", headers=ts_headers).status_code == 404
        assert client.get("/api/health", headers=ts_headers).status_code == 404
        # Secret-token RSS route MUST succeed over Tailscale Funnel.
        r_rss = client.get(f"/f/{token}/feeds/{feed.slug}.xml", headers=ts_headers)
        assert r_rss.status_code == 200
        # Local LAN host retains full Web UI access with zero password.
        lan_headers = {"host": "macmini.local:8080"}
        assert client.get("/", headers=lan_headers).status_code == 200
        assert client.get("/settings", headers=lan_headers).status_code == 200


def test_initial_feed_add_does_not_autodownload_only_future_episodes_trigger(tmp_path, monkeypatch):
    import asyncio

    from podaddeduct import app as app_mod

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    (tmp_path / "audio").mkdir(exist_ok=True)
    db.init_db()
    feed = db.create_feed(slug="show1", upstream_url="https://example.com/rss", title="Show 1")

    rss_initial = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Show 1</title>
      <item><title>Ep Old</title><guid>guid-old</guid>
        <enclosure url="https://example.com/old.mp3" length="1000" type="audio/mpeg" />
      </item>
    </channel></rss>"""

    rss_with_new = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Show 1</title>
      <item><title>Ep Brand New</title><guid>guid-new</guid>
        <enclosure url="https://example.com/new.mp3" length="1000" type="audio/mpeg" />
      </item>
      <item><title>Ep Old</title><guid>guid-old</guid>
        <enclosure url="https://example.com/old.mp3" length="1000" type="audio/mpeg" />
      </item>
    </channel></rss>"""

    queued: list[int] = []

    async def fake_enqueue(ep_id: int, **kwargs):
        queued.append(ep_id)
        return True

    monkeypatch.setattr(app_mod, "enqueue_episode", fake_enqueue)

    # 1) Initial import on show add: queues NOTHING.
    asyncio.run(app_mod.sync_feed_episodes(feed, queue_recent=False, autodl=False, raw=rss_initial))
    assert queued == []

    # 2) Subsequent poll with no new episodes: still queues NOTHING.
    asyncio.run(app_mod.sync_feed_episodes(feed, queue_recent=False, autodl=True, raw=rss_initial))
    assert queued == []

    # 3) Subsequent poll when a brand-new episode is posted: queues ONLY the new episode.
    eps = asyncio.run(app_mod.sync_feed_episodes(feed, queue_recent=False, autodl=True, raw=rss_with_new))
    new_ep = next(e for e in eps if e.title == "Ep Brand New")
    assert queued == [new_ep.id]


def test_agent_json_api_add_by_name_status_and_delete(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from podaddeduct import app as app_mod

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    (tmp_path / "audio").mkdir(exist_ok=True)
    db.init_db()

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>ABC Podcast</title>
      <item><title>Latest Ep</title><guid>g-latest</guid>
        <enclosure url="https://example.com/latest.mp3" length="1234" type="audio/mpeg" />
      </item>
    </channel></rss>"""

    async def fake_search(term: str, *, limit: int = 12):
        return [
            {
                "name": "ABC Podcast",
                "author": "ABC",
                "feed_url": "https://example.com/abc.rss",
                "artwork": "https://example.com/abc.jpg",
                "episodes": 10,
            }
        ]

    async def fake_fetch(url: str):
        return rss_xml

    queued: list[int] = []

    async def fake_enqueue(ep_id: int, **kwargs):
        queued.append(ep_id)
        return True

    monkeypatch.setattr("podaddeduct.search.search_podcasts", fake_search)
    monkeypatch.setattr(app_mod, "fetch_feed_bytes", fake_fetch)
    monkeypatch.setattr(app_mod, "enqueue_episode", fake_enqueue)

    with TestClient(app_mod.app) as client:
        r_add = client.post("/api/shows", json={"name": "abc", "process_latest": True})
        assert r_add.status_code == 201, r_add.text
        body = r_add.json()
        assert body["ok"] is True
        slug = body["show"]["slug"]
        assert body["show"]["artwork_url"] == "https://example.com/abc.jpg"
        assert "/f/" in body["show"]["overcast_url"]
        assert len(body["queued_episode_ids"]) == 1
        assert queued == body["queued_episode_ids"]

        r_st = client.get("/api/status")
        assert r_st.status_code == 200
        assert r_st.json()["shows_count"] == 1

        r_eps = client.get(f"/api/shows/{slug}/episodes")
        assert r_eps.status_code == 200
        assert r_eps.json()["episodes"][0]["title"] == "Latest Ep"

        r_del = client.delete(f"/api/shows/{slug}")
        assert r_del.status_code == 200
        assert client.get("/api/shows").json()["shows"] == []


def test_stats_page_and_api_stats(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from podaddeduct import app as app_mod

    feed, ep, _ = _setup(tmp_path, monkeypatch)
    db.update_episode(
        ep.id,
        status="ready",
        duration_seconds=540.0,
        ad_ranges_json=json.dumps([{"start": 100.0, "end": 160.0, "sponsor": "Aura"}]),
        error="Detected via: parakeet-mlx + gemini-3.5-flash-lite (flex/minimal) · 3.2s · $0.0042",
    )

    with TestClient(app_mod.app) as client:
        r_html = client.get("/stats")
        assert r_html.status_code == 200
        assert "Statistics" in r_html.text
        assert "$0.0042" in r_html.text
        assert "1m 00s" in r_html.text

        r_json = client.get("/api/stats")
        assert r_json.status_code == 200
        data = r_json.json()
        assert data["totals"]["episodes_processed"] == 1
        assert data["totals"]["ads_removed"] == 1
        assert data["totals"]["saved_seconds"] == pytest.approx(60.0)
        assert data["totals"]["cost_usd"] == pytest.approx(0.0042)
        assert data["shows"][0]["slug"] == feed.slug
        assert data["recent"][0]["model"] == "gemini-3.5-flash-lite"
