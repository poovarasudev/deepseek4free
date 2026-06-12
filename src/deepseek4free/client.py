"""Synchronous OpenAI-compatible DeepSeek client.

Usage mirrors ``openai>=1.0``::

    from deepseek4free import DeepSeek

    client = DeepSeek(auth_token="...")        # or DEEPSEEK_AUTH_TOKEN env var
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Hello"}],
    )
    print(resp.choices[0].message.content)

The DeepSeek-specific ``thinking`` and ``search`` toggles are accepted either as
keyword arguments or via ``extra_body={"thinking": True, "search": True}``.

For native, stateful threading (server-side history, raw thinking stream) use the
opt-in ``client.sessions`` API.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional, Union, overload

from ._messages import flatten_messages
from ._response import (
    CompletionAccumulator,
    event_to_chunk,
    resolve_flags,
    start,
)
from ._session import DeepSeekSession
from ._transport import Transport
from .config import DeepSeekConfig
from .cookies import CookieProvider, resolve_cookie_provider
from .pow import DeepSeekPOW
from .types import ChatCompletion, ChatCompletionChunk


class DeepSeek:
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
        self._transport = Transport(self._config, self._cookie_provider)
        self._session_layer = DeepSeekSession(self._transport, DeepSeekPOW())

        self.chat = Chat(self)
        self.sessions = NativeSessions(self)

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> "DeepSeek":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class Chat:
    def __init__(self, client: DeepSeek):
        self.completions = Completions(client)


class Completions:
    def __init__(self, client: DeepSeek):
        self._client = client

    @overload
    def create(
        self, *, messages: List[Dict[str, Any]], stream: bool = False, **kwargs: Any
    ) -> ChatCompletion: ...

    def create(
        self,
        *,
        messages: List[Dict[str, Any]],
        model: str = "deepseek-chat",
        stream: bool = False,
        thinking: Optional[bool] = None,
        search: Optional[bool] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        **_ignored: Any,
    ) -> Union[ChatCompletion, Iterator[ChatCompletionChunk]]:
        thinking_on, search_on = resolve_flags(model, thinking, search, extra_body)
        prompt = flatten_messages(messages)

        session = self._client._session_layer
        session_id = session.create_session()
        events = session.completion(
            session_id, prompt, thinking=thinking_on, search=search_on
        )

        if stream:
            return self._stream(events, model)
        return self._collect(events, model)

    def _stream(self, events, model: str) -> Iterator[ChatCompletionChunk]:
        completion_id, created = start()
        for event in events:
            yield event_to_chunk(model, completion_id, created, event)

    def _collect(self, events, model: str) -> ChatCompletion:
        completion_id, created = start()
        acc = CompletionAccumulator(model, completion_id, created)
        for event in events:
            acc.add(event)
        return acc.build()


class NativeSessions:
    """Opt-in access to DeepSeek's stateful, threaded session API.

    Unlike the OpenAI-compatible surface, this preserves server-side history via
    ``parent_message_id`` and yields raw :class:`StreamEvent`s (thinking/content).
    """

    def __init__(self, client: DeepSeek):
        self._session_layer = client._session_layer

    def create(self) -> str:
        return self._session_layer.create_session()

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
