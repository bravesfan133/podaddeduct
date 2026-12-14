from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from podaddeduct import db
from podaddeduct.config import settings


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    (tmp_path / "audio").mkdir(exist_ok=True)
    db.init_db()
    return tmp_path


def test_migrate_opencode_to_gemini(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    db.set_global_settings({"gemini_model": "opencode/nemotron-3-ultra-free"})
    with db.connect() as conn:
        conn.execute("DELETE FROM kv WHERE key = ?", ("_migrated_gemini_detector_v3",))
    db.init_db()
    assert db.runtime_str("gemini_model") == "gemini-3.5-flash-lite"


def test_kv_overrides_env_default(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    db.set_global_settings({"gemini_model": "gemini-2.0-flash-lite"})
    assert db.models_to_try() == ["gemini-2.0-flash-lite"]
    db.clear_global_settings(["gemini_model"])
    # Migration / env default fills gemini-3.5-flash
    assert "gemini" in db.runtime_str("gemini_model")


def test_runtime_coercion(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    assert db.runtime_bool("delete_original_after_cut") is True
    assert db.runtime_int("process_recent", minimum=1) == settings.process_recent
    assert db.runtime_float("min_ad_seconds", minimum=1.0) == settings.min_ad_seconds
    db.set_global_settings({"delete_original_after_cut": "false", "process_recent": "7"})
    assert db.runtime_bool("delete_original_after_cut") is False
    assert db.runtime_int("process_recent", minimum=1) == 7
    db.set_global_settings({"process_recent": "not-a-number"})
    assert db.runtime_int("process_recent", minimum=1) == 1


def test_public_base_prefers_configured(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import public_base
    from starlette.requests import Request

    db.set_global_settings({"public_base_url": "https://podcasts.example.com/"})
    scope = {"type": "http", "headers": [(b"host", b"127.0.0.1:8080")], "query_string": b""}
    assert public_base(Request(scope)) == "https://podcasts.example.com"
    db.clear_global_settings(["public_base_url"])
    assert "192.168" in public_base(Request(scope)) or "127.0.0.1" in public_base(Request(scope))


def test_global_save_accepts_new_fields(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app

    with TestClient(app) as client:
        r = client.post(
            "/settings/global",
            data={"settings_form": "1", "min_ad_seconds": "12", "gemini_model": "gemini-3.6-flash",
                  "public_base_url": "https://podcasts.example.com",
                  "delete_original_after_cut": "on"},
            follow_redirects=False,
        )
        assert r.status_code == 303
        assert r.headers["location"].startswith("/settings?saved=settings")
    assert db.runtime_float("min_ad_seconds") == 12.0
    assert db.runtime_str("gemini_model") == "gemini-3.6-flash"
    assert db.runtime_bool("delete_original_after_cut") is True
    assert db.runtime_str("public_base_url") == "https://podcasts.example.com"


def test_global_save_rejects_bad_values(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app

    with TestClient(app) as client:
        r = client.post(
            "/settings/global",
            data={"settings_form": "1", "min_ad_seconds": "abc",
                  "public_base_url": "http://192.168.1.5:8080"},
            follow_redirects=False,
        )
        assert r.status_code == 303
        assert "err=" in r.headers["location"]
        assert r.headers["location"].startswith("/settings?")
    assert db.get_global_settings()["min_ad_seconds"] == ""
    assert db.get_global_settings()["public_base_url"] == ""


def test_password_set_change_remove(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app
    from podaddeduct.secrets import get_app_password

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        r = client.post("/settings/password", data={"new": "s3cret", "confirm": "s3cret"},
                        follow_redirects=False)
        assert r.status_code == 303 and "saved=password" in r.headers["location"]
        assert get_app_password() == "s3cret"
        assert client.get("/", follow_redirects=False).status_code == 303
        r = client.post("/login", data={"password": "s3cret"})
        assert r.status_code == 200
        r = client.post("/settings/password",
                        data={"current": "nope", "new": "x", "confirm": "x"},
                        follow_redirects=False)
        assert "err=" in r.headers["location"]
        assert get_app_password() == "s3cret"
        r = client.post("/settings/password",
                        data={"current": "s3cret", "new": "n3w", "confirm": "n3w"},
                        follow_redirects=False)
        assert "saved=password" in r.headers["location"]
        r = client.post("/login", data={"password": "n3w"})
        assert r.status_code == 200
        r = client.post("/settings/password",
                        data={"current": "n3w", "new": "", "confirm": ""},
                        follow_redirects=False)
        assert "saved=password-off" in r.headers["location"]
        assert get_app_password() == ""
        assert client.get("/").status_code == 200


def test_ad_detection_test_defaults_to_gemini(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from types import SimpleNamespace
    from podaddeduct import secrets as sec_mod
    from podaddeduct.app import app

    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text="OK"))
    )
    with (
        patch.object(sec_mod, "get_gemini_api_key", return_value="AIza-test"),
        patch("google.genai.Client", return_value=fake_client),
        TestClient(app) as client,
    ):
        r = client.post("/api/gemini-test", json={})
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["provider"] == "gemini"


def test_ad_detection_test_gemini_model_without_key(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct import secrets as sec_mod
    from podaddeduct.app import app

    with (
        patch.object(sec_mod, "get_gemini_api_key", return_value=None),
        patch("google.genai.Client", side_effect=AssertionError("must not call Gemini")),
        TestClient(app) as client,
    ):
        r = client.post("/api/gemini-test", json={"model": "gemini-3.5-flash-lite"})
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False
        assert body["provider"] == "gemini"
        assert "Gemini API key" in body["error"]


def test_settings_page_renders(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app

    with TestClient(app) as client:
        r = client.get("/settings")
        assert r.status_code == 200
        for section in ("Storage", "Ad detection", "Processing", "Server", "podaddeduct v", "Gemini"):
            assert section in r.text, section
        assert "adDetectionTest" in r.text
        assert "opencode" not in r.text.lower()
        assert "OpenCode" not in r.text
        assert "gemini-3.5-flash" in r.text
        assert "Test against Gemini" in r.text


def test_mutating_routes_need_login(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app
    from podaddeduct.secrets import set_app_password

    set_app_password("s3cret")
    try:
        with TestClient(app, follow_redirects=False) as client:
            assert client.post("/settings/global", data={}).status_code == 303
            assert client.post("/feeds", data={"upstream_url": "https://x.test/rss"}).status_code == 303
            assert client.post("/settings/zen-key", data={}).status_code == 303
            assert client.post("/settings/gemini-key", data={}).status_code == 303
            assert client.post("/import-opml", files={"file": ("a.opml", b"<opml/>")}).status_code == 303
            assert client.get("/api/search?q=x").status_code == 401
            assert client.get("/api/storage").status_code == 401
            assert client.get("/export.opml").status_code == 303
            feed = db.create_feed(slug="open", upstream_url="https://x.test/rss", title="O")
            assert client.get("/feeds/open.xml").status_code == 200
    finally:
        set_app_password("")


def test_login_throttle(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    import podaddeduct.app as app_mod
    from podaddeduct.app import app
    from podaddeduct.secrets import set_app_password

    app_mod._login_attempts.clear()
    set_app_password("s3cret")
    try:
        with TestClient(app) as client:
            for _ in range(5):
                r = client.post("/login", data={"password": "wrong"})
                assert r.status_code == 200
            r = client.post("/login", data={"password": "wrong"})
            assert r.status_code == 429
            app_mod._login_attempts.clear()
            r = client.post("/login", data={"password": "s3cret"})
            assert r.status_code == 200
    finally:
        set_app_password("")
        app_mod._login_attempts.clear()


def test_show_page_paginates(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app

    feed = db.create_feed(slug="big", upstream_url="https://x.test/rss", title="Big")
    for i in range(55):
        db.upsert_episode(
            feed.id,
            guid=f"g{i}",
            title=f"Ep {i}",
            enclosure_url=f"https://x.test/{i}.mp3",
            pub_date=None,
        )
    with TestClient(app) as client:
        r = client.get("/shows/big")
        assert r.status_code == 200
        assert "Page 1 of" in r.text
        assert r.text.count("<tr data-ep-id=") == 50
        r2 = client.get("/shows/big?page=2")
        assert r2.status_code == 200
        assert r2.text.count("<tr data-ep-id=") == 5


def test_saving_model_does_not_disable_delete_original(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app

    db.set_global_settings({"delete_original_after_cut": "true"})
    with TestClient(app) as client:
        # Saving Ad Detection form (no delete_original_present marker) keeps delete_original_after_cut=True.
        r1 = client.post(
            "/settings/global",
            data={"settings_form": "1", "gemini_model": "gemini-4-hydrogen"},
            follow_redirects=False,
        )
        assert r1.status_code == 303
        assert db.runtime_bool("delete_original_after_cut") is True

        # Saving Processing form with delete_original_present=1 and checkbox unchecked turns it False.
        r2 = client.post(
            "/settings/global",
            data={"settings_form": "1", "delete_original_present": "1"},
            follow_redirects=False,
        )
        assert r2.status_code == 303
        assert db.runtime_bool("delete_original_after_cut") is False


def test_global_save_accepts_audio_format_bitrate_escalation_and_back_catalog(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app

    with TestClient(app) as client:
        r = client.post(
            "/settings/global",
            data={
                "settings_form": "1",
                "audio_format": "m4a",
                "audio_bitrate": "64k",
                "gemini_escalation_model": "gemini-4-hydrogen",
                "include_back_catalog_present": "1",
                "include_back_catalog": "1",
            },
            follow_redirects=False,
        )
        assert r.status_code == 303
        assert "err=" not in (r.headers.get("location") or "")
        assert db.runtime_str("audio_format") == "m4a"
        assert db.runtime_str("audio_bitrate") == "64k"
        assert db.runtime_str("gemini_escalation_model") == "gemini-4-hydrogen"
        assert db.runtime_bool("include_back_catalog") is True

        bad = client.post(
            "/settings/global",
            data={"settings_form": "1", "audio_format": "wav", "audio_bitrate": "320k"},
            follow_redirects=False,
        )
        assert bad.status_code == 303
        assert "err=" in (bad.headers.get("location") or "")


def test_rss_episodes_global_and_show_labels_and_unlimited_limit(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    from podaddeduct.app import app

    feed = db.create_feed(slug="labels", upstream_url="https://example.com/labels.xml", title="Labels")
    with TestClient(app) as client:
        s_page = client.get("/settings")
        assert s_page.status_code == 200
        assert 'id="rss-episodes"' in s_page.text
        assert "All episodes (process older on demand)" in s_page.text
        assert "Episodes per feed" in s_page.text
        assert "Pocket Casts" not in s_page.text

        show_page = client.get(f"/shows/{feed.slug}")
        assert show_page.status_code == 200
        assert 'href="/settings#rss-episodes"' in show_page.text
        assert "All episodes (process older on demand)" in show_page.text
        assert "Pocket Casts" not in show_page.text

        r_save = client.post(
            "/settings/global",
            data={"include_back_catalog": "1", "feed_item_limit": "0"},
            follow_redirects=False,
        )
        assert r_save.status_code == 303
        assert "err=" not in (r_save.headers.get("location") or "")
        assert db.runtime_bool("include_back_catalog") is True
        assert db.runtime_int("feed_item_limit", minimum=0, maximum=5000) == 0
