from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from podaddeduct import db
from podaddeduct.config import settings


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    (tmp_path / "audio").mkdir(exist_ok=True)
    db.init_db()
    return tmp_path


def test_feed_settings_roundtrip(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    feed = db.create_feed(slug="s1", upstream_url="https://example.com/rss", title="S")
    defaults = db.get_feed_settings(feed)
    assert defaults["auto_download"] is True
    assert defaults["keep_last"] == 5
    updated = db.update_feed_settings(feed.id, {"keep_last": 2, "auto_download": False})
    assert db.get_feed_settings(updated)["keep_last"] == 2
    assert db.get_feed_settings(updated)["auto_download"] is False


def test_global_settings_roundtrip(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    g = db.get_global_settings()
    assert g["max_cache_gb"] == "3.0"
    db.set_global_settings({"max_cache_gb": "1.5", "bogus": "x"})
    assert db.get_global_settings()["max_cache_gb"] == "1.5"


def test_janitor_keep_last(tmp_path, monkeypatch):
    from podaddeduct.retain import run_janitor

    _setup(tmp_path, monkeypatch)
    db.set_global_settings({"max_cache_gb": "10", "delete_after_days": "365"})
    feed = db.create_feed(slug="s2", upstream_url="https://example.com/rss2", title="S2")
    db.update_feed_settings(feed.id, {"keep_last": 2})
    ids = []
    for i in range(4):
        # Distinct dates: g3 newest. Ordering must follow pubdate, not row id.
        ep = db.upsert_episode(feed.id, guid=f"g{i}", title=f"E{i}",
                               enclosure_url=f"https://e/{i}.mp3",
                               pub_date=f"Mon, 0{i + 1} Jan 2026 00:00:00 GMT")
        p = tmp_path / "audio" / f"{ep.id}.clean.mp3"
        p.write_bytes(b"x" * 100)
        db.update_episode(ep.id, clean_audio_path=str(p), size_bytes=100, status="ready")
        ids.append(ep.id)
    summary = run_janitor()
    assert summary["evicted"] == 2
    # Newest two kept (highest ids), oldest evicted but rows + marks preserved
    assert db.get_episode(ids[3]).clean_audio_path is not None
    assert db.get_episode(ids[2]).clean_audio_path is not None
    assert db.get_episode(ids[0]).clean_audio_path is None
    assert db.get_episode(ids[0]).status == "pending"


def test_janitor_global_cap(tmp_path, monkeypatch):
    from podaddeduct.retain import run_janitor

    _setup(tmp_path, monkeypatch)
    db.set_global_settings({"max_cache_gb": "0.001", "delete_after_days": "365"})
    feed = db.create_feed(slug="s3", upstream_url="https://example.com/rss3", title="S3")
    db.update_feed_settings(feed.id, {"keep_last": 50})
    for i in range(3):
        ep = db.upsert_episode(feed.id, guid=f"c{i}", title=f"E{i}",
                               enclosure_url=f"https://e/{i}.mp3", pub_date=None)
        p = tmp_path / "audio" / f"{ep.id}.clean.mp3"
        p.write_bytes(b"x" * 500_000)
        db.update_episode(ep.id, clean_audio_path=str(p), size_bytes=500_000, status="ready")
    summary = run_janitor()
    assert summary["evicted"] >= 1
    assert summary["bytes"] <= summary["limit_bytes"] + 500_000


def test_audio_head_queues_nothing(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app

    feed = db.create_feed(slug="s4", upstream_url="https://example.com/rss4", title="S4")
    ep = db.upsert_episode(feed.id, guid="h1", title="E",
                           enclosure_url="https://example.com/ep.mp3", pub_date=None)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.head(f"/audio/{ep.id}")
    # Strict no-fallback: uncleaned episodes return 503 Retry-After: 45 on HEAD and queue nothing.
    assert resp.status_code == 503
    assert resp.headers.get("retry-after") == "45"
    assert db.get_episode(ep.id).status == "pending"


def test_audio_redirects_while_working(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app
    from podaddeduct.process import _queued

    feed = db.create_feed(slug="s5", upstream_url="https://example.com/rss5", title="S5")
    ep = db.upsert_episode(feed.id, guid="g1", title="E",
                           enclosure_url="https://example.com/ep.mp3", pub_date=None)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get(f"/audio/{ep.id}", follow_redirects=False)
    # Strict no-fallback: never serve raw ad-filled publisher audio; queue + 503 Retry-After: 45.
    assert resp.status_code == 503
    assert resp.headers.get("retry-after") == "45"
    assert ep.id in _queued or db.get_episode(ep.id).status in ("pending", "working")
    _queued.discard(ep.id)


def test_audio_redirects_after_janitor_eviction(tmp_path, monkeypatch):
    """Evicted episodes re-queue with 503 Retry-After: 45 instead of falling back to raw ads."""
    from podaddeduct.app import app
    from podaddeduct.process import _queued
    from podaddeduct.retain import run_janitor

    _setup(tmp_path, monkeypatch)
    db.set_global_settings({"max_cache_gb": "10", "delete_after_days": "365"})
    feed = db.create_feed(slug="s5b", upstream_url="https://example.com/rss5b", title="S5b")
    db.update_feed_settings(feed.id, {"keep_last": 1})
    older = db.upsert_episode(
        feed.id, guid="old", title="Old",
        enclosure_url="https://example.com/old.mp3",
        pub_date="Mon, 01 Jan 2026 00:00:00 GMT",
    )
    newer = db.upsert_episode(
        feed.id, guid="new", title="New",
        enclosure_url="https://example.com/new.mp3",
        pub_date="Tue, 02 Jan 2026 00:00:00 GMT",
    )
    for ep in (older, newer):
        p = tmp_path / "audio" / f"{ep.id}.clean.mp3"
        p.write_bytes(b"x" * 100)
        db.update_episode(ep.id, clean_audio_path=str(p), size_bytes=100, status="ready")

    run_janitor()
    older = db.get_episode(older.id)
    assert older is not None
    assert older.clean_audio_path is None
    assert older.status == "pending"

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get(f"/audio/{older.id}", follow_redirects=False)
    assert resp.status_code == 503
    assert resp.headers.get("retry-after") == "45"
    _queued.discard(older.id)

    # Newer kept file still serves locally.
    resp2 = client.get(f"/audio/{newer.id}", follow_redirects=False)
    assert resp2.status_code == 200


def test_secret_token_feed_and_audio_routes(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app
    from podaddeduct.secrets import get_feed_token

    feed = db.create_feed(slug="tokshow", upstream_url="https://example.com/tok.rss", title="Tok Show")
    ep = db.upsert_episode(feed.id, guid="t1", title="Ep 1",
                           enclosure_url="https://example.com/t1.mp3", pub_date=None)
    clean = tmp_path / "audio" / f"{ep.id}.clean.mp3"
    clean.write_bytes(b"ID3" + b"y" * 200)
    db.update_episode(ep.id, clean_audio_path=str(clean), size_bytes=203, status="ready")

    tok = get_feed_token()
    client = TestClient(app, raise_server_exceptions=False)
    # Invalid token -> 404
    assert client.get(f"/f/wrong-token/feeds/{feed.slug}.xml").status_code == 404
    assert client.get(f"/f/wrong-token/audio/{ep.id}").status_code == 404

    # Valid token -> 200 RSS XML containing tokenized enclosure URL + 200 clean MP3
    r_xml = client.get(f"/f/{tok}/feeds/{feed.slug}.xml")
    assert r_xml.status_code == 200
    assert f"/f/{tok}/audio/{ep.id}" in r_xml.text
    r_mp3 = client.get(f"/f/{tok}/audio/{ep.id}")
    assert r_mp3.status_code == 200
    assert len(r_mp3.content) == 203



def test_audio_serves_clean_with_size_tracking(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app

    feed = db.create_feed(slug="s6", upstream_url="https://example.com/rss6", title="S6")
    ep = db.upsert_episode(feed.id, guid="g1", title="E",
                           enclosure_url="https://example.com/ep.mp3", pub_date=None)
    clean = tmp_path / "audio" / f"{ep.id}.clean.mp3"
    clean.write_bytes(b"ID3" + b"x" * 500)
    db.update_episode(ep.id, clean_audio_path=str(clean), status="ready")
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get(f"/audio/{ep.id}")
    assert resp.status_code == 200
    assert db.get_episode(ep.id).size_bytes == 503


def test_janitor_skips_working_and_excluded_and_ondemand_episodes(tmp_path, monkeypatch):
    from podaddeduct import process as proc_mod
    from podaddeduct.retain import run_janitor

    _setup(tmp_path, monkeypatch)
    db.set_global_settings({"max_cache_gb": "10", "delete_after_days": "365"})
    feed = db.create_feed(slug="guard", upstream_url="https://example.com/guard.xml", title="Guard")
    db.update_feed_settings(feed.id, {"keep_last": 1})

    eps = []
    for i in range(4):
        ep = db.upsert_episode(
            feed.id,
            guid=f"g-{i}",
            title=f"Ep {i}",
            enclosure_url=f"https://example.com/g-{i}.mp3",
            pub_date=f"Mon, 0{i + 1} Jan 2025 00:00:00 GMT",
        )
        p = tmp_path / "audio" / f"{ep.id}.clean.m4a"
        p.write_bytes(b"a" * 512)
        db.update_episode(ep.id, clean_audio_path=str(p), status="ready", size_bytes=512)
        eps.append(ep)

    # Newest is eps[3]; eps[0], eps[1], eps[2] are beyond keep_last=1.
    # Mark eps[0] as working, eps[1] as exclude_ids, eps[2] as ondemand.
    db.update_episode(eps[0].id, status="working")
    proc_mod.mark_ondemand(eps[2].id)
    try:
        res = run_janitor(exclude_ids={eps[1].id})
        assert res["evicted"] == 0
        assert (tmp_path / "audio" / f"{eps[0].id}.clean.m4a").exists()
        assert (tmp_path / "audio" / f"{eps[1].id}.clean.m4a").exists()
        assert (tmp_path / "audio" / f"{eps[2].id}.clean.m4a").exists()
        assert (tmp_path / "audio" / f"{eps[3].id}.clean.m4a").exists()
    finally:
        proc_mod.clear_ondemand()


def test_dismiss_episode_removes_files_and_hides_status(tmp_path, monkeypatch):
    from podaddeduct.retain import dismiss_episode

    _setup(tmp_path, monkeypatch)
    feed = db.create_feed(slug="dis", upstream_url="https://example.com/dis.xml", title="Dismiss")
    ep = db.upsert_episode(
        feed.id,
        guid="d-1",
        title="Skip Me",
        enclosure_url="https://example.com/d1.mp3",
        pub_date="Mon, 01 Jan 2025 00:00:00 GMT",
    )
    bin_p = tmp_path / "audio" / f"{ep.id}.bin"
    marker_p = tmp_path / "audio" / f"{ep.id}.bin.complete"
    clean_p = tmp_path / "audio" / f"{ep.id}.clean.m4a"
    bin_p.write_bytes(b"raw")
    marker_p.write_bytes(b"1")
    clean_p.write_bytes(b"clean")
    db.update_episode(ep.id, audio_path=str(bin_p), clean_audio_path=str(clean_p), status="ready", size_bytes=8)

    updated = dismiss_episode(ep.id)
    assert updated is not None
    assert updated.status == "dismissed"
    assert updated.clean_audio_path is None
    assert updated.audio_path is None
    assert updated.size_bytes == 0
    assert not bin_p.exists()
    assert not marker_p.exists()
    assert not clean_p.exists()

    # Re-syncing upstream RSS preserves dismissed status and excludes it from pending count.
    db.upsert_episodes_batch(
        feed.id,
        [{"guid": "d-1", "title": "Skip Me", "enclosure_url": "https://example.com/d1-new.mp3", "pub_date": None}],
    )
    assert db.get_episode(ep.id).status == "dismissed"
    assert db.count_episodes(feed.id, status_filter="pending") == 0


def test_janitor_prunes_old_unready_transcripts_only(tmp_path, monkeypatch):
    import os
    import time
    from podaddeduct.retain import run_janitor

    _setup(tmp_path, monkeypatch)
    tdir = tmp_path / "transcripts"
    tdir.mkdir(exist_ok=True)
    feed = db.create_feed(slug="tr", upstream_url="https://example.com/tr.xml", title="Tr")
    ep_ready = db.upsert_episode(feed.id, guid="r1", title="Ready", enclosure_url="https://example.com/r1.mp3", pub_date=None)
    db.update_episode(ep_ready.id, status="ready")
    ep_pending = db.upsert_episode(feed.id, guid="p1", title="Pending", enclosure_url="https://example.com/p1.mp3", pub_date=None)
    ep_recent = db.upsert_episode(feed.id, guid="p2", title="Recent", enclosure_url="https://example.com/p2.mp3", pub_date=None)

    p_ready_old = tdir / f"{ep_ready.id}.parakeet.json"
    p_pending_old = tdir / f"{ep_pending.id}.parakeet.json"
    p_pending_new = tdir / f"{ep_recent.id}.parakeet.json"
    for p in (p_ready_old, p_pending_old, p_pending_new):
        p.write_text('{"segments":[]}', encoding="utf-8")

    old_ts = time.time() - 40 * 86400
    os.utime(p_ready_old, (old_ts, old_ts))
    os.utime(p_pending_old, (old_ts, old_ts))

    run_janitor(transcript_max_age_days=30)
    assert p_ready_old.exists()
    assert not p_pending_old.exists()
    assert p_pending_new.exists()
