"""Asynchronous HTTP transport built on curl_cffi's AsyncSession.

Mirrors :class:`deepseek4free._transport.Transport` so the async client layer
can stay structurally identical to the sync one.
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Dict, Optional

from curl_cffi.requests import AsyncSession, RequestsError

from .config import DeepSeekConfig
from .cookies import CookieProvider
from ._transport import _is_cloudflare, _raise_for_status
from .errors import APIError, CloudflareError, NetworkError

logger = logging.getLogger("deepseek4free")


class AsyncTransport:
    def __init__(self, config: DeepSeekConfig, cookie_provider: CookieProvider):
        self._config = config
        self._cookies = cookie_provider
        self._session = AsyncSession()

    async def aclose(self) -> None:
        try:
            await self._session.close()
        except Exception:  # pragma: no cover - best effort
            pass

    def _url(self, endpoint: str) -> str:
        return f"{self._config.base_url}{endpoint}"

    async def request(
        self,
        method: str,
        endpoint: str,
        json_data: Dict[str, Any],
        *,
        pow_response: Optional[str] = None,
    ) -> Any:
        url = self._url(endpoint)
        last_error: Optional[Exception] = None

        for attempt in range(self._config.max_retries):
            try:
                response = await self._session.request(
                    method=method,
                    url=url,
                    headers=self._config.headers(pow_response),
                    json=json_data,
                    cookies=self._cookies.get_cookies(),
                    impersonate=self._config.impersonate,
                    timeout=self._config.timeout,
                )
            except RequestsError as exc:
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

    async def stream(
        self,
        method: str,
        endpoint: str,
        json_data: Dict[str, Any],
        *,
        pow_response: Optional[str] = None,
    ) -> AsyncIterator[bytes]:
        url = self._url(endpoint)
        try:
            response = await self._session.request(
                method=method,
                url=url,
                headers=self._config.headers(pow_response),
                json=json_data,
                cookies=self._cookies.get_cookies(),
                impersonate=self._config.impersonate,
                stream=True,
                timeout=self._config.timeout,
            )
        except RequestsError as exc:
            raise NetworkError(f"Network error during streaming: {exc}") from exc

        if response.status_code != 200:
            error_text = ""
            async for line in response.aiter_lines():
                error_text = line.decode("utf-8", "ignore") if isinstance(line, bytes) else str(line)
                break
            _raise_for_status(response.status_code, error_text)

        try:
            async for line in response.aiter_lines():
                yield line if isinstance(line, bytes) else str(line).encode("utf-8")
        except RequestsError as exc:
            raise NetworkError(f"Network error during streaming: {exc}") from exc
        finally:
            await response.aclose()
