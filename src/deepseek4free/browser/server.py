"""Optional HTTP cookie service (Cloudflare bypass as a sidecar).

Run this on a host/container that has a browser and a display (or Xvfb). Other
services fetch cookies over HTTP and inject them into the core client — keeping
the heavy browser dependency out of every app.

    python -m deepseek4free.browser.server --headless
    curl "http://localhost:8000/cookies?url=https://chat.deepseek.com"

Requires the ``[browser]`` extra.
"""

from __future__ import annotations

import argparse
import atexit
import os
import re
from typing import Dict, Optional
from urllib.parse import urlparse

from .browsers import find_browser_path

DOCKER_MODE = os.getenv("DOCKERMODE", "false").lower() == "true"
SERVER_PORT = int(os.getenv("SERVER_PORT", "8000"))

_PRIVATE_IP = re.compile(
    r"^(127\.0\.0\.1|localhost|0\.0\.0\.0|::1|10\.\d+\.\d+\.\d+|"
    r"172\.1[6-9]\.\d+\.\d+|172\.2[0-9]\.\d+\.\d+|172\.3[0-1]\.\d+\.\d+|"
    r"192\.168\.\d+\.\d+)$"
)


def is_safe_url(url: str) -> bool:
    parsed = urlparse(url)
    host = parsed.hostname
    if (host and _PRIVATE_IP.match(host)) or parsed.scheme == "file":
        return False
    return True


def _build_app(log: bool):
    from fastapi import FastAPI, HTTPException, Response
    from pydantic import BaseModel

    from .cloudflare import CloudflareBypasser

    app = FastAPI(title="deepseek4free cookie service")
    browser_path = find_browser_path()

    class CookieResponse(BaseModel):
        cookies: Dict[str, str]
        user_agent: str

    def bypass(url: str, retries: int, proxy: Optional[str]):
        from DrissionPage import ChromiumOptions, ChromiumPage

        options = ChromiumOptions().auto_port()
        if browser_path:
            options.set_paths(browser_path=browser_path)
        if DOCKER_MODE:
            options.set_argument("--no-sandbox")
            options.set_argument("--disable-gpu")
        options.headless(False)
        if proxy:
            options.set_proxy(proxy)
        driver = ChromiumPage(addr_or_opts=options)
        driver.get(url)
        import time

        time.sleep(5)
        CloudflareBypasser(driver, retries, log).bypass()
        return driver

    @app.get("/cookies", response_model=CookieResponse)
    async def get_cookies(url: str, retries: int = 5, proxy: Optional[str] = None):
        if not is_safe_url(url):
            raise HTTPException(status_code=400, detail="Invalid URL")
        try:
            driver = bypass(url, retries, proxy)
            cookies = {c.get("name", ""): c.get("value", " ") for c in driver.cookies()}
            ua = driver.user_agent
            driver.quit()
            return CookieResponse(cookies=cookies, user_agent=ua)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(e))

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Cloudflare cookie service")
    parser.add_argument("--nolog", action="store_true", help="Disable logging")
    parser.add_argument("--headless", action="store_true", help="Use a virtual display (Linux)")
    args = parser.parse_args()

    display = None
    if args.headless or DOCKER_MODE:
        try:
            from pyvirtualdisplay import Display

            display = Display(visible=0, size=(1920, 1080))
            display.start()
            atexit.register(lambda: display and display.stop())
        except Exception as e:  # noqa: BLE001
            print(f"Warning: could not start virtual display: {e}")

    app = _build_app(log=not args.nolog)
    uvicorn.run(app, host="0.0.0.0", port=SERVER_PORT)


if __name__ == "__main__":
    main()
