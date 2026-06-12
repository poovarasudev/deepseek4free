"""deepseek4free — OpenAI-compatible client for the DeepSeek web chat (unofficial).

Quick start::

    from deepseek4free import DeepSeek

    client = DeepSeek(auth_token="...")  # or set DEEPSEEK_AUTH_TOKEN
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Hello"}],
    )
    print(resp.choices[0].message.content)
"""

from .async_client import AsyncDeepSeek
from .client import DeepSeek
from .config import DeepSeekConfig
from .cookies import (
    CallableCookieProvider,
    CookieProvider,
    EnvCookieProvider,
    FileCookieProvider,
    StaticCookieProvider,
)
from .errors import (
    APIError,
    AuthenticationError,
    CloudflareError,
    DeepSeekError,
    NetworkError,
    RateLimitError,
)
from .types import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Choice,
    ChoiceDelta,
    ChunkChoice,
)

__version__ = "0.2.0"

__all__ = [
    "DeepSeek",
    "AsyncDeepSeek",
    "DeepSeekConfig",
    # cookies
    "CookieProvider",
    "StaticCookieProvider",
    "CallableCookieProvider",
    "EnvCookieProvider",
    "FileCookieProvider",
    # errors
    "DeepSeekError",
    "AuthenticationError",
    "RateLimitError",
    "NetworkError",
    "CloudflareError",
    "APIError",
    # types
    "ChatCompletion",
    "ChatCompletionChunk",
    "ChatCompletionMessage",
    "Choice",
    "ChoiceDelta",
    "ChunkChoice",
    "__version__",
]
