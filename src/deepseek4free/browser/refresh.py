"""Capture Cloudflare ``cf_clearance`` cookies with a real browser.

Two entry points:

* :func:`capture_cookies` / the ``deepseek4free-cookies`` CLI — produce a
  ``cookies.json`` you then feed to the core client via
  :class:`~deepseek4free.cookies.FileCookieProvider` or ``DEEPSEEK_COOKIES``.
* :class:`RefreshingCookieProvider` — a cookie provider whose ``refresh()`` drives
  the browser on demand, so a long-running app can self-heal when Cloudflare
  rotates the cookie. Heavy; opt in explicitly.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Optional

from ..cookies import CookieProvider
from .browsers import find_browser_path

DEFAULT_URL = "https://chat.deepseek.com"


def capture_cookies(
    url: str = DEFAULT_URL,
    *,
    headless: bool = False,
    retries: int = 5,
    proxy: Optional[str] = None,
    log: bool = True,
) -> Dict[str, object]:
    """Open a browser, solve Cloudflare, and return ``{cookies, user_agent}``."""
    # Imported lazily so the [browser] extra is only needed at call time.
    from DrissionPage import ChromiumOptions, ChromiumPage

    from .cloudflare import CloudflareBypasser

    browser_path = find_browser_path()
    if not browser_path:
        raise RuntimeError(
            "No Chrome/Chromium browser found. Install one or set DEEPSEEK_BROWSER_PATH."
        )

    options = ChromiumOptions().auto_port()
    options.set_paths(browser_path=browser_path)
    options.headless(headless)
    if proxy:
        options.set_proxy(proxy)

    driver = ChromiumPage(addr_or_opts=options)
    try:
        driver.get(url)
        time.sleep(5)
        CloudflareBypasser(driver, retries, log).bypass()
        cookies = {c.get("name", ""): c.get("value", " ") for c in driver.cookies()}
        return {"cookies": cookies, "user_agent": driver.user_agent}
    finally:
        driver.quit()


def save_cookies(path: str, data: Dict[str, object]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


class RefreshingCookieProvider(CookieProvider):
    """Cookie provider that re-captures via browser when ``refresh()`` is called.

    Optionally persists to ``cache_path`` so restarts reuse the last capture.
    """

    def __init__(
        self,
        url: str = DEFAULT_URL,
        *,
        headless: bool = False,
        cache_path: Optional[str] = None,
        proxy: Optional[str] = None,
    ):
        self._url = url
        self._headless = headless
        self._cache_path = cache_path
        self._proxy = proxy
        self._cookies: Dict[str, str] = {}
        if cache_path and os.path.exists(cache_path):
            self._load_cache(cache_path)

    def _load_cache(self, path: str) -> None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._cookies = dict(data.get("cookies", {}))
        except (FileNotFoundError, json.JSONDecodeError):
            self._cookies = {}

    def get_cookies(self) -> Dict[str, str]:
        if not self._cookies:
            self.refresh()
        return dict(self._cookies)

    def refresh(self) -> bool:
        data = capture_cookies(
            self._url, headless=self._headless, proxy=self._proxy
        )
        new = dict(data.get("cookies", {}))  # type: ignore[arg-type]
        changed = new != self._cookies
        self._cookies = new
        if self._cache_path:
            save_cookies(self._cache_path, data)
        return changed


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="deepseek4free-cookies",
        description="Capture Cloudflare cookies for chat.deepseek.com.",
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", "-o", default="cookies.json")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--proxy", default=None)
    args = parser.parse_args()

    print(f"Capturing cookies from {args.url} ...")
    data = capture_cookies(
        args.url, headless=args.headless, retries=args.retries, proxy=args.proxy
    )
    cookies = data.get("cookies", {})  # type: ignore[assignment]
    if "cf_clearance" not in cookies:
        print("Warning: cf_clearance not present in captured cookies.")
    save_cookies(args.output, data)
    print(f"Saved cookies to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
