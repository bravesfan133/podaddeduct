from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from podaddeduct import overcast_ping


@pytest.fixture(autouse=True)
def _reset_overcast_debounce():
    overcast_ping.reset_ping_debounce()
    yield
    overcast_ping.reset_ping_debounce()


def test_build_ping_params_excludes_token_and_scopes_to_show():
    p = overcast_ping.build_ping_params("https://host.example.ts.net/", "my-show-123")
    assert p == {"urlprefix": "https://host.example.ts.net/f/", "urlcontains": "/feeds/my-show-123.xml"}
    subscribed = "https://host.example.ts.net/f/SECRET/feeds/my-show-123.xml"
    assert subscribed.startswith(p["urlprefix"])
    assert p["urlcontains"] in subscribed[len(p["urlprefix"]):]


def test_build_ping_params_skips_unreachable_bases():
    assert overcast_ping.build_ping_params("", "s") is None
    assert overcast_ping.build_ping_params("http://192.168.0.33:8080", "s") is None
    assert overcast_ping.build_ping_params("https://localhost", "s") is None
    assert overcast_ping.build_ping_params("https://h.example", "") is None


def test_ping_never_raises_and_skips_without_base(monkeypatch):
    ep = MagicMock(feed_id=1)
    feed = MagicMock(slug="s")
    monkeypatch.setattr(overcast_ping.db, "get_episode", lambda i: ep)
    monkeypatch.setattr(overcast_ping.db, "get_feed", lambda i: feed)
    monkeypatch.setattr(overcast_ping, "overcast_public_base", lambda: "")
    post = MagicMock()
    monkeypatch.setattr(overcast_ping, "_http_post", post)
    assert overcast_ping.ping_overcast_for_episode(5) is False
    post.assert_not_called()

    monkeypatch.setattr(overcast_ping, "overcast_public_base", lambda: "https://h.example")
    post.side_effect = RuntimeError("boom")
    assert overcast_ping.ping_overcast_for_episode(5) is False


def test_ping_posts_scoped_params_and_clears_cache(monkeypatch):
    from podaddeduct import app as app_mod

    ep = MagicMock(feed_id=1)
    feed = MagicMock(slug="s")
    monkeypatch.setattr(overcast_ping.db, "get_episode", lambda i: ep)
    monkeypatch.setattr(overcast_ping.db, "get_feed", lambda i: feed)
    monkeypatch.setattr(overcast_ping, "overcast_public_base", lambda: "https://h.example")
    app_mod._feed_cache[("s", "https://h.example", "tok")] = (0.0, b"x")
    app_mod._feed_cache[("other", "https://h.example", "tok")] = (0.0, b"y")
    post = MagicMock(return_value=MagicMock(status_code=200))
    monkeypatch.setattr(overcast_ping, "_http_post", post)
    assert overcast_ping.ping_overcast_for_episode(5) is True
    post.assert_called_once()
    assert post.call_args.kwargs["data"] == {"urlprefix": "https://h.example/f/", "urlcontains": "/feeds/s.xml"}
    assert ("s", "https://h.example", "tok") not in app_mod._feed_cache
    assert ("other", "https://h.example", "tok") in app_mod._feed_cache
    app_mod._feed_cache.pop(("other", "https://h.example", "tok"), None)


def test_ping_debounces_duplicate_feed_within_window(monkeypatch):
    ep = MagicMock(feed_id=1)
    feed = MagicMock(slug="debounced-show")
    monkeypatch.setattr(overcast_ping.db, "get_episode", lambda i: ep)
    monkeypatch.setattr(overcast_ping.db, "get_feed", lambda i: feed)
    monkeypatch.setattr(overcast_ping, "overcast_public_base", lambda: "https://h.example")
    post = MagicMock(return_value=MagicMock(status_code=200))
    monkeypatch.setattr(overcast_ping, "_http_post", post)

    assert overcast_ping.ping_overcast_for_episode(10, min_interval_s=120.0) is True
    assert overcast_ping.ping_overcast_for_episode(11, min_interval_s=120.0) is False
    post.assert_called_once()
