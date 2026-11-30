from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from podaddeduct import db, process, secrets, webhook
from podaddeduct.app import app
from podaddeduct.config import settings
from podaddeduct.intervals import Interval


@pytest.fixture()
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.delenv("WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    db.init_db()
    return tmp_path


def test_format_duration_and_cost():
    assert webhook.format_duration(0) == "0:00"
    assert webhook.format_duration(56) == "0:56"
    assert webhook.format_duration(176) == "2:56"
    assert webhook.format_duration(663) == "11:03"
    assert webhook.format_duration(3665) == "1:01:05"
    assert webhook.format_cost(0.0) == "$0.00"
    assert webhook.format_cost(0.0004) == "$0.00"
    assert webhook.format_cost(0.123) == "$0.12"


def test_format_episode_ready_message_matches_minuspod_style():
    msg = webhook.format_episode_ready_message(
        feed_title="Crain & Cone",
        episode_title="College Football Week 5 PREDICTIONS with Brooks Austin",
        ads_removed=3,
        time_removed_seconds=176,
        processing_seconds=56,
        cost_usd=0.0,
        episode_url="https://podcasts.example.com/episodes/42",
    )
    assert msg == (
        "✅ **Crain & Cone**\n"
        "**College Football Week 5 PREDICTIONS with Brooks Austin**\n"
        "Ads removed: **3** | Time removed: **2:56**\n"
        "Processing: 0:56 | Cost: $0.00\n"
        "https://podcasts.example.com/episodes/42"
    )


def test_build_payload_by_provider():
    discord_url = "https://discord.com/api/webhooks/12345/secret-token"
    p_discord = webhook.build_payload(discord_url, "hello", event="episode.ready")
    assert p_discord == {"content": "hello", "flags": 4}

    slack_url = "https://hooks.slack.com/services/T000/B000/XXXX"
    p_slack = webhook.build_payload(slack_url, "hello", event="episode.ready")
    assert p_slack == {"text": "hello"}

    generic_url = "https://example.com/hook"
    p_gen = webhook.build_payload(generic_url, "hello", event="episode.ready", data={"episode_id": 7})
    assert p_gen["content"] == "hello"
    assert p_gen["text"] == "hello"
    assert p_gen["event"] == "episode.ready"
    assert p_gen["episode_id"] == 7


def test_webhook_secret_storage_and_masking(isolated_data, monkeypatch):
    assert secrets.get_webhook_url() is None
    assert secrets.webhook_url_status() == {"configured": False, "source": None, "hint": ""}

    # Env fallback
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.com/api/webhooks/999/envtoken1234")
    assert secrets.get_webhook_url() == "https://discord.com/api/webhooks/999/envtoken1234"
    st = secrets.webhook_url_status()
    assert st["configured"] is True
    assert st["source"] == "env"
    assert "envtoken" not in st["hint"]
    assert st["hint"].endswith("1234")

    # UI overrides env
    secrets.set_webhook_url("https://discord.com/api/webhooks/888/uitoken9876")
    assert secrets.get_webhook_url() == "https://discord.com/api/webhooks/888/uitoken9876"
    st2 = secrets.webhook_url_status()
    assert st2["source"] == "ui"
    assert "uitoken" not in st2["hint"]
    assert st2["hint"].endswith("9876")

    # Clearing falls back to env
    secrets.set_webhook_url(None)
    assert secrets.get_webhook_url() == "https://discord.com/api/webhooks/999/envtoken1234"


def test_notify_episode_ready_posts_expected_discord_message(isolated_data, monkeypatch):
    feed = db.create_feed("crain-and-cone", "https://example.com/feed.xml", "Crain & Cone")
    ep = db.upsert_episode(
        feed.id,
        "guid-1",
        "College Football Week 5 PREDICTIONS with Brooks Austin",
        "https://example.com/ep1.mp3",
        None,
    )
    db.update_episode(
        ep.id,
        status="ready",
        ad_ranges_json=json.dumps([
            {"start": 0.0, "end": 60.0},
            {"start": 300.0, "end": 360.0},
            {"start": 600.0, "end": 656.0},
        ]),
        metrics_json=json.dumps({"cost_usd": 0.0003, "stt_seconds": 20.0, "llm_seconds": 30.0, "cut_seconds": 6.0}),
    )
    db.set_global_settings({"public_base_url": "https://pods.example.com"})
    secrets.set_webhook_url("https://discord.com/api/webhooks/123/abc")

    posted = {}

    def fake_post(url, json=None, timeout=None):
        posted["url"] = url
        posted["json"] = json
        resp = MagicMock()
        resp.status_code = 204
        resp.text = ""
        return resp

    monkeypatch.setattr(webhook.httpx, "post", fake_post)

    ok = webhook.notify_episode_ready(ep.id, processing_seconds=56.0)
    assert ok is True
    assert posted["url"] == "https://discord.com/api/webhooks/123/abc"
    assert posted["json"]["flags"] == 4
    assert posted["json"]["content"] == (
        "✅ **Crain & Cone**\n"
        "**College Football Week 5 PREDICTIONS with Brooks Austin**\n"
        "Ads removed: **3** | Time removed: **2:56**\n"
        "Processing: 0:56 | Cost: $0.00\n"
        f"https://pods.example.com/episodes/{ep.id}"
    )


def test_finalize_notifies_only_when_notify_true(isolated_data, monkeypatch):
    feed = db.create_feed("show", "https://example.com/feed.xml", "My Show")
    ep = db.upsert_episode(feed.id, "g1", "Ep 1", "https://example.com/1.mp3", None)
    audio = isolated_data / "audio" / f"{ep.id}.bin"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"fake-audio")

    def fake_cut(src, ads, dst, **kwargs):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"clean-audio")

    monkeypatch.setattr(process, "cut_and_normalize", fake_cut)
    monkeypatch.setattr(process, "probe_duration", lambda p: 600.0)
    monkeypatch.setattr("podaddeduct.retain.run_janitor", lambda: None)

    calls = []
    monkeypatch.setattr(
        process,
        "notify_episode_ready",
        lambda eid, **kw: calls.append((eid, kw)) or True,
    )

    # notify=False (e.g. cache re-cut) should not send a webhook
    process._finalize(ep.id, audio, 600.0, [Interval(10.0, 40.0)], notify=False)
    assert calls == []

    # notify=True (fresh detection) should send a webhook
    audio.write_bytes(b"fake-audio")
    process._finalize(
        ep.id,
        audio,
        600.0,
        [Interval(10.0, 40.0)],
        metrics={"cost_usd": 0.01},
        notify=True,
        started_at=0.0,
    )
    assert len(calls) == 1
    assert calls[0][0] == ep.id
    assert calls[0][1]["cost_usd"] == 0.01


def test_settings_routes_and_test_endpoint(isolated_data, monkeypatch):
    client = TestClient(app)

    r = client.get("/settings")
    assert r.status_code == 200
    assert "Notifications" in r.text
    assert "/settings/webhook" in r.text

    # Reject invalid URL
    r_bad = client.post("/settings/webhook", data={"webhook_url": "ftp://bad"}, follow_redirects=False)
    assert r_bad.status_code == 303
    assert "err=" in r_bad.headers["location"]
    assert secrets.get_webhook_url() is None

    # Save valid URL
    r_ok = client.post(
        "/settings/webhook",
        data={"webhook_url": "https://discord.com/api/webhooks/111/secret2222"},
        follow_redirects=False,
    )
    assert r_ok.status_code == 303
    assert r_ok.headers["location"] == "/settings?saved=webhook"
    assert secrets.get_webhook_url() == "https://discord.com/api/webhooks/111/secret2222"

    # Settings page masks the secret token
    r2 = client.get("/settings")
    assert "secret2222" not in r2.text
    assert "2222" in r2.text

    # Test webhook endpoint
    def fake_post(url, json=None, timeout=None):
        resp = MagicMock()
        resp.status_code = 204
        resp.text = ""
        return resp

    monkeypatch.setattr(webhook.httpx, "post", fake_post)
    r_test = client.post("/api/webhook-test", json={})
    assert r_test.status_code == 200
    assert r_test.json()["ok"] is True

    # Remove webhook
    r_rm = client.post("/settings/webhook", data={"clear": "1"}, follow_redirects=False)
    assert r_rm.status_code == 303
    assert r_rm.headers["location"] == "/settings?saved=webhook-off"
    assert secrets.get_webhook_url() is None
