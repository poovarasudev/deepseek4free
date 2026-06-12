"""Cookie providers.

The DeepSeek web edge sits behind Cloudflare, which requires a ``cf_clearance``
cookie. Capturing that cookie needs a real browser, which is a heavy, host-bound
dependency we deliberately keep *out* of the request path. Instead, callers
inject cookies through a :class:`CookieProvider`:

* :class:`StaticCookieProvider` — a dict you already have.
* :class:`EnvCookieProvider` — JSON in an environment variable (great for Docker).
* :class:`FileCookieProvider` — the ``cookies.json`` written by the browser extra.
* :class:`CallableCookieProvider` — wrap any function returning a cookie dict.

A provider may optionally implement :meth:`refresh` so the transport can attempt
a single re-capture when Cloudflare blocks a request. The default is a no-op, so
the lightweight core never tries to spawn a browser.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Dict, Optional, Union


class CookieProvider:
    """Base class: returns cookies for each request, optionally refreshable."""

    def get_cookies(self) -> Dict[str, str]:
        return {}

    def refresh(self) -> bool:
        """Try to obtain fresh cookies. Return True if cookies changed."""
        return False


class StaticCookieProvider(CookieProvider):
    def __init__(self, cookies: Optional[Dict[str, str]] = None):
        self._cookies = dict(cookies or {})

    def get_cookies(self) -> Dict[str, str]:
        return dict(self._cookies)


class CallableCookieProvider(CookieProvider):
    """Wrap a callable. ``refresh`` simply calls it again."""

    def __init__(self, fn: Callable[[], Dict[str, str]]):
        self._fn = fn
        self._cache: Dict[str, str] = {}

    def get_cookies(self) -> Dict[str, str]:
        if not self._cache:
            self._cache = dict(self._fn() or {})
        return dict(self._cache)

    def refresh(self) -> bool:
        new = dict(self._fn() or {})
        changed = new != self._cache
        self._cache = new
        return changed


class EnvCookieProvider(CookieProvider):
    """Read cookies from an environment variable holding JSON.

    Accepts either a bare ``{"cf_clearance": "..."}`` object or the
    ``{"cookies": {...}}`` envelope written by the browser extra.
    """

    def __init__(self, env_var: str = "DEEPSEEK_COOKIES"):
        self._env_var = env_var

    def get_cookies(self) -> Dict[str, str]:
        raw = os.getenv(self._env_var)
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        if isinstance(data, dict) and "cookies" in data:
            return dict(data.get("cookies") or {})
        return dict(data) if isinstance(data, dict) else {}

    def refresh(self) -> bool:
        # Re-reading the env var is cheap; report whether it yields anything.
        return bool(self.get_cookies())


class FileCookieProvider(CookieProvider):
    """Read cookies from a JSON file (the ``cookies.json`` envelope)."""

    def __init__(self, path: Union[str, Path]):
        self._path = Path(path)

    def get_cookies(self) -> Dict[str, str]:
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return dict(data.get("cookies", {}) if isinstance(data, dict) else {})

    def refresh(self) -> bool:
        return bool(self.get_cookies())


def resolve_cookie_provider(
    cookies: Union[None, Dict[str, str], CookieProvider, Callable[[], Dict[str, str]]] = None,
) -> CookieProvider:
    """Coerce the ``cookies=`` constructor argument into a CookieProvider.

    Resolution order when nothing is passed:
    1. ``DEEPSEEK_COOKIES`` env var (JSON), then
    2. ``DEEPSEEK_COOKIES_FILE`` env var (path), else
    3. an empty static provider.
    """
    if cookies is None:
        env_provider = EnvCookieProvider()
        if env_provider.get_cookies():
            return env_provider
        file_path = os.getenv("DEEPSEEK_COOKIES_FILE")
        if file_path:
            return FileCookieProvider(file_path)
        return StaticCookieProvider()
    if isinstance(cookies, CookieProvider):
        return cookies
    if isinstance(cookies, dict):
        return StaticCookieProvider(cookies)
    if callable(cookies):
        return CallableCookieProvider(cookies)
    raise TypeError(f"Unsupported cookies argument: {type(cookies)!r}")


__all__ = [
    "CookieProvider",
    "StaticCookieProvider",
    "CallableCookieProvider",
    "EnvCookieProvider",
    "FileCookieProvider",
    "resolve_cookie_provider",
]
