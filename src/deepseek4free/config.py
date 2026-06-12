"""Configuration for the DeepSeek client.

Values come from (in priority order): explicit constructor arguments, then
environment variables, then sensible defaults. Centralising the headers and
``impersonate`` target here means that when the DeepSeek web app bumps its
version, callers can override a single value instead of patching the library.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional

from .errors import AuthenticationError

DEFAULT_BASE_URL = "https://chat.deepseek.com/api/v0"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
)
DEFAULT_IMPERSONATE = "chrome120"
DEFAULT_APP_VERSION = "20241129.1"


def _env(*names: str) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


@dataclass
class DeepSeekConfig:
    """Immutable-ish settings bundle shared by transport, session and clients."""

    auth_token: str
    base_url: str = DEFAULT_BASE_URL
    user_agent: str = DEFAULT_USER_AGENT
    impersonate: str = DEFAULT_IMPERSONATE
    app_version: str = DEFAULT_APP_VERSION
    timeout: Optional[float] = None
    max_retries: int = 2
    extra_headers: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.auth_token or not isinstance(self.auth_token, str):
            raise AuthenticationError(
                "Invalid auth token. Pass auth_token=... or set DEEPSEEK_AUTH_TOKEN."
            )
        if self.max_retries < 1:
            raise ValueError("max_retries must be >= 1")

    @classmethod
    def resolve(
        cls,
        auth_token: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        user_agent: Optional[str] = None,
        impersonate: Optional[str] = None,
        app_version: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> "DeepSeekConfig":
        """Build a config from explicit args, falling back to env vars."""
        return cls(
            auth_token=auth_token or _env("DEEPSEEK_AUTH_TOKEN") or "",
            base_url=base_url or _env("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL,
            user_agent=user_agent or _env("DEEPSEEK_USER_AGENT") or DEFAULT_USER_AGENT,
            impersonate=impersonate or _env("DEEPSEEK_IMPERSONATE") or DEFAULT_IMPERSONATE,
            app_version=app_version or _env("DEEPSEEK_APP_VERSION") or DEFAULT_APP_VERSION,
            timeout=timeout,
            max_retries=max_retries if max_retries is not None else 2,
            extra_headers=extra_headers or {},
        )

    def headers(self, pow_response: Optional[str] = None) -> Dict[str, str]:
        """Build request headers, optionally with a solved proof-of-work."""
        headers = {
            "accept": "*/*",
            "accept-language": (
                "en,fr-FR;q=0.9,fr;q=0.8,es-ES;q=0.7,es;q=0.6,"
                "en-US;q=0.5,am;q=0.4,de;q=0.3"
            ),
            "authorization": f"Bearer {self.auth_token}",
            "content-type": "application/json",
            "origin": "https://chat.deepseek.com",
            "referer": "https://chat.deepseek.com/",
            "user-agent": self.user_agent,
            "x-app-version": self.app_version,
            "x-client-locale": "en_US",
            "x-client-platform": "web",
            "x-client-version": "1.0.0-always",
        }
        headers.update(self.extra_headers)
        if pow_response:
            headers["x-ds-pow-response"] = pow_response
        return headers
