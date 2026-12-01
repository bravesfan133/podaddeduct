"""Pytest defaults."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_real_overcast_ping(monkeypatch):
    """Never let a test reach overcast.fm; tests that need it patch _http_post themselves."""
    from podaddeduct import overcast_ping

    def _blocked(*args, **kwargs):
        raise RuntimeError("real Overcast ping blocked in tests")

    monkeypatch.setattr(overcast_ping, "_http_post", _blocked)
