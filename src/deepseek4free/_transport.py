"""Synchronous HTTP transport built on curl_cffi.

Responsibilities, kept in one place so the session and client layers stay thin:

* Hold a reusable curl_cffi ``Session`` (connection reuse).
* Attach headers + cookies + browser impersonation.
* Detect Cloudflare interstitials and ask the cookie provider to refresh once.
* Map status codes to the typed exception hierarchy.

Both a JSON ``request`` and a line-streaming ``stream`` are provided.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterator, Optional

from curl_cffi import requests

from .config import DeepSeekConfig
from .cookies import CookieProvider
from .errors import (
    APIError,
    AuthenticationError,
    CloudflareError,
    NetworkError,
    RateLimitError,
)

logger = logging.getLogger("deepseek4free")

_CLOUDFLARE_MARKERS = ("<!DOCTYPE html>", "Just a moment")


def _is_cloudflare(text: str) -> bool:
    return all(marker in text for marker in _CLOUDFLARE_MARKERS)


def _raise_for_status(status_code: int, text: str) -> None:
    if status_code == 401:
        raise AuthenticationError("Invalid or expired authentication token")
    if status_code == 429:
        raise RateLimitError("API rate limit exceeded")
    if status_code >= 500:
        raise APIError(f"Server error occurred: {text}", status_code)
    if status_code != 200:
        raise APIError(f"API request failed: {text}", status_code)


class Transport:
    def __init__(self, config: DeepSeekConfig, cookie_provider: CookieProvider):
        self._config = config
        self._cookies = cookie_provider
        self._session = requests.Session()

    def close(self) -> None:
        try:
            self._session.close()
        except Exception:  # pragma: no cover - best effort
            pass

    def _url(self, endpoint: str) -> str:
        return f"{self._config.base_url}{endpoint}"

    def request(
        self,
        method: str,
        endpoint: str,
        json_data: Dict[str, Any],
        *,
        pow_response: Optional[str] = None,
    ) -> Any:
        """Perform a JSON request, retrying once through a cookie refresh on Cloudflare."""
        url = self._url(endpoint)
        last_error: Optional[Exception] = None

        for attempt in range(self._config.max_retries):
            try:
                response = self._session.request(
                    method=method,
                    url=url,
                    headers=self._config.headers(pow_response),
                    json=json_data,
                    cookies=self._cookies.get_cookies(),
                    impersonate=self._config.impersonate,
                    timeout=self._config.timeout,
                )
            except requests.RequestsError as exc:  # network-level
                raise NetworkError(f"Network error occurred: {exc}") from exc

            text = response.text
            if _is_cloudflare(text):
                logger.warning("Cloudflare interstitial detected (attempt %d).", attempt + 1)
                if attempt < self._config.max_retries - 1 and self._cookies.refresh():
                    continue
                last_error = CloudflareError(
                    "Blocked by Cloudflare. Refresh the cf_clearance cookie "
                    "(see the [browser] extra) and retry."
                )
                break

            _raise_for_status(response.status_code, text)

            try:
                return response.json()
            except json.JSONDecodeError as exc:
                raise APIError("Invalid JSON response from server") from exc

        raise last_error or APIError("Failed to bypass Cloudflare after multiple attempts")

    def stream(
        self,
        method: str,
        endpoint: str,
        json_data: Dict[str, Any],
        *,
        pow_response: Optional[str] = None,
    ) -> Iterator[bytes]:
        """Stream raw SSE lines from an endpoint."""
        url = self._url(endpoint)
        try:
            response = self._session.request(
                method=method,
                url=url,
                headers=self._config.headers(pow_response),
                json=json_data,
                cookies=self._cookies.get_cookies(),
                impersonate=self._config.impersonate,
                stream=True,
                timeout=self._config.timeout,
            )
        except requests.RequestsError as exc:
            raise NetworkError(f"Network error during streaming: {exc}") from exc

        if response.status_code != 200:
            error_text = next(response.iter_lines(), b"").decode("utf-8", "ignore")
            _raise_for_status(response.status_code, error_text)

        try:
            for line in response.iter_lines():
                yield line
        except requests.RequestsError as exc:
            raise NetworkError(f"Network error during streaming: {exc}") from exc
