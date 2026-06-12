"""Asynchronous OpenAI-compatible DeepSeek client.

Structural mirror of :mod:`deepseek4free.client`::

    from deepseek4free import AsyncDeepSeek

    async with AsyncDeepSeek(auth_token="...") as client:
        resp = await client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Hello"}],
        )
        print(resp.choices[0].message.content)

        async for chunk in await client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        ):
            print(chunk.choices[0].delta.content or "", end="")
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Union

from ._async_transport import AsyncTransport
from ._messages import flatten_messages
from ._response import (
    CompletionAccumulator,
    event_to_chunk,
    resolve_flags,
    start,
)
from ._session import AsyncDeepSeekSession
from .config import DeepSeekConfig
from .cookies import CookieProvider, resolve_cookie_provider
from .pow import DeepSeekPOW
from .types import ChatCompletion, ChatCompletionChunk


class AsyncDeepSeek:
    def __init__(
        self,
        auth_token: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        cookies: Union[None, Dict[str, str], CookieProvider, Callable[[], Dict[str, str]]] = None,
        impersonate: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        config: Optional[DeepSeekConfig] = None,
    ):
        self._config = config or DeepSeekConfig.resolve(
            auth_token,
            base_url=base_url,
            impersonate=impersonate,
            timeout=timeout,
            max_retries=max_retries,
        )
        self._cookie_provider = resolve_cookie_provider(cookies)
        self._transport = AsyncTransport(self._config, self._cookie_provider)
        self._session_layer = AsyncDeepSeekSession(self._transport, DeepSeekPOW())

        self.chat = AsyncChat(self)
        self.sessions = AsyncNativeSessions(self)

    async def aclose(self) -> None:
        await self._transport.aclose()

    async def __aenter__(self) -> "AsyncDeepSeek":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()


class AsyncChat:
    def __init__(self, client: AsyncDeepSeek):
        self.completions = AsyncCompletions(client)


class AsyncCompletions:
    def __init__(self, client: AsyncDeepSeek):
        self._client = client

    async def create(
        self,
        *,
        messages: List[Dict[str, Any]],
        model: str = "deepseek-chat",
        stream: bool = False,
        thinking: Optional[bool] = None,
        search: Optional[bool] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        **_ignored: Any,
    ) -> Union[ChatCompletion, AsyncIterator[ChatCompletionChunk]]:
        thinking_on, search_on = resolve_flags(model, thinking, search, extra_body)
        prompt = flatten_messages(messages)

        session = self._client._session_layer
        session_id = await session.create_session()

        if stream:
            # Return an async generator; PoW + request happen on first iteration.
            return self._stream(session, session_id, prompt, thinking_on, search_on, model)
        return await self._collect(session, session_id, prompt, thinking_on, search_on, model)

    async def _stream(
        self, session, session_id, prompt, thinking_on, search_on, model
    ) -> AsyncIterator[ChatCompletionChunk]:
        completion_id, created = start()
        async for event in session.completion(
            session_id, prompt, thinking=thinking_on, search=search_on
        ):
            yield event_to_chunk(model, completion_id, created, event)

    async def _collect(
        self, session, session_id, prompt, thinking_on, search_on, model
    ) -> ChatCompletion:
        completion_id, created = start()
        acc = CompletionAccumulator(model, completion_id, created)
        async for event in session.completion(
            session_id, prompt, thinking=thinking_on, search=search_on
        ):
            acc.add(event)
        return acc.build()


class AsyncNativeSessions:
    def __init__(self, client: AsyncDeepSeek):
        self._session_layer = client._session_layer

    async def create(self) -> str:
        return await self._session_layer.create_session()

    def completion(
        self,
        session_id: str,
        prompt: str,
        *,
        parent_message_id: Optional[str] = None,
        thinking: bool = False,
        search: bool = False,
    ):
        return self._session_layer.completion(
            session_id,
            prompt,
            parent_message_id=parent_message_id,
            thinking=thinking,
            search=search,
        )
