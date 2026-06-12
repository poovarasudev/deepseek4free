"""Exception hierarchy for deepseek4free."""

from typing import Optional


class DeepSeekError(Exception):
    """Base exception for all DeepSeek API errors."""


class AuthenticationError(DeepSeekError):
    """Raised when authentication fails (missing/invalid/expired token)."""


class RateLimitError(DeepSeekError):
    """Raised when the API rate limit is exceeded."""


class NetworkError(DeepSeekError):
    """Raised when network communication fails."""


class CloudflareError(DeepSeekError):
    """Raised when Cloudflare blocks the request and cookies could not be refreshed."""


class APIError(DeepSeekError):
    """Raised when the API returns an unexpected error response."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


__all__ = [
    "DeepSeekError",
    "AuthenticationError",
    "RateLimitError",
    "NetworkError",
    "CloudflareError",
    "APIError",
]
