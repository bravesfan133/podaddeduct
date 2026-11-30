from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("podaddeduct.tailscale")

_MACOS_TAILSCALE_PATHS = (
    "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
    "/opt/homebrew/bin/tailscale",
    "/usr/local/bin/tailscale",
)
_APPROVAL_URL_RE = re.compile(r"https://login\.tailscale\.com/f/funnel\S*")


@dataclass
class FunnelStatus:
    available: bool = False
    active: bool = False
    dns_name: str = ""
    base_url: str = ""
    exposed_path: str = ""
    needs_approval_url: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "active": self.active,
            "dns_name": self.dns_name,
            "base_url": self.base_url,
            "exposed_path": self.exposed_path,
            "needs_approval_url": self.needs_approval_url,
            "error": self.error,
        }


_state = FunnelStatus()


def get_funnel_status() -> FunnelStatus:
    return _state


def active_base_url() -> str:
    return _state.base_url if _state.active else ""


def find_tailscale() -> str | None:
    for candidate in _MACOS_TAILSCALE_PATHS:
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return shutil.which("tailscale")


def _tailscale_dns_name(ts_bin: str) -> tuple[bool, str, str]:
    """Return (running, dns_name, error)."""
    try:
        res = subprocess.run(
            [ts_bin, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception as exc:
        return False, "", f"tailscale status failed: {exc}"
    if res.returncode != 0:
        return False, "", (res.stderr or res.stdout or "tailscale not running").strip()[:200]
    try:
        data = json.loads(res.stdout or "{}")
    except json.JSONDecodeError as exc:
        return False, "", f"invalid tailscale status json: {exc}"
    state = str(data.get("BackendState") or "")
    dns = str((data.get("Self") or {}).get("DNSName") or "").strip().rstrip(".")
    if state != "Running" or not dns:
        return False, dns, f"Tailscale state is {state or 'unknown'}"
    return True, dns, ""


def _current_funnel_config(ts_bin: str) -> dict[str, Any]:
    try:
        res = subprocess.run(
            [ts_bin, "funnel", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and (res.stdout or "").strip():
            return json.loads(res.stdout)
    except Exception:
        pass
    return {}


def _is_path_configured(cfg: dict[str, Any], dns: str, token_path: str, port: int) -> bool:
    """True when Funnel is enabled for `dns:443` and exposes ONLY `token_path` -> localhost:port."""
    allow = cfg.get("AllowFunnel") or {}
    host_key = f"{dns}:443"
    if not allow.get(host_key):
        return False
    web = (cfg.get("Web") or {}).get(host_key) or {}
    handlers = web.get("Handlers") or {}
    # Strictly ensure the root web UI is NOT exposed and ONLY our secret token path is mounted.
    if set(handlers.keys()) != {token_path}:
        return False
    proxy = str((handlers.get(token_path) or {}).get("Proxy") or "")
    expected = f"http://127.0.0.1:{port}{token_path}"
    return proxy.rstrip("/") == expected.rstrip("/")


def ensure_funnel(*, token: str, port: int) -> FunnelStatus:
    """Configure Tailscale Funnel automatically to expose ONLY /f/{token} (never the Web UI).

    Safe and non-blocking: if Funnel is not yet enabled on the user's tailnet,
    captures Tailscale's one-time approval URL so the Web UI can show a click-to-approve button.
    """
    global _state

    if os.environ.get("PYTEST_CURRENT_TEST"):
        return _state

    ts_bin = find_tailscale()
    if not ts_bin:
        _state = FunnelStatus(available=False, error="Tailscale CLI not installed")
        return _state

    running, dns, err = _tailscale_dns_name(ts_bin)
    if not running or not dns:
        _state = FunnelStatus(available=True, dns_name=dns, error=err or "Tailscale not connected")
        return _state

    token_path = f"/f/{token}"
    base_url = f"https://{dns}"

    cfg = _current_funnel_config(ts_bin)
    if _is_path_configured(cfg, dns, token_path, port):
        _state = FunnelStatus(
            available=True,
            active=True,
            dns_name=dns,
            base_url=base_url,
            exposed_path=token_path,
        )
        return _state

    # Clear any stale root or old-token serve/funnel config before mounting ONLY /f/{token}.
    if cfg:
        try:
            subprocess.run([ts_bin, "funnel", "reset"], capture_output=True, text=True, timeout=5)
        except Exception:
            pass

    target = f"http://127.0.0.1:{port}{token_path}"
    cmd = [ts_bin, "funnel", "--bg", f"--set-path={token_path}", target]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        out, _ = proc.communicate(timeout=6)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        rc = -1

    output = (out or "").strip()
    m = _APPROVAL_URL_RE.search(output)
    if m:
        approval_url = m.group(0)
        logger.warning("Tailscale Funnel requires one-time approval on tailnet: %s", approval_url)
        _state = FunnelStatus(
            available=True,
            active=False,
            dns_name=dns,
            base_url=base_url,
            exposed_path=token_path,
            needs_approval_url=approval_url,
            error="Funnel is not enabled on your tailnet yet.",
        )
        return _state

    if rc == 0:
        cfg_after = _current_funnel_config(ts_bin)
        if _is_path_configured(cfg_after, dns, token_path, port) or "Funnel on" in output or "Available on the internet" in output:
            logger.info("Tailscale Funnel active: %s%s -> 127.0.0.1:%d (Web UI stays LAN-only)", base_url, token_path, port)
            _state = FunnelStatus(
                available=True,
                active=True,
                dns_name=dns,
                base_url=base_url,
                exposed_path=token_path,
            )
            return _state

    safe_err = output.replace(token, "<token>")[:240] or f"tailscale funnel exited with {rc}"
    logger.warning("Tailscale Funnel setup did not complete: %s", safe_err)
    _state = FunnelStatus(
        available=True,
        active=False,
        dns_name=dns,
        base_url=base_url,
        exposed_path=token_path,
        error=safe_err,
    )
    return _state
