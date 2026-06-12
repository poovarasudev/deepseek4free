"""Native DeepSeek session layer.

This is the thin, faithful wrapper around DeepSeek's *own* stateful endpoints
(create session, solve PoW, stream a completion). It deals in
:class:`~deepseek4free._chunks.StreamEvent` objects; the OpenAI-compatible shape
is applied one layer up, in the client.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, Iterator, Optional

from ._async_transport import AsyncTransport
from ._chunks import ChunkParser, StreamEvent
from ._transport import Transport
from .errors import APIError
from .pow import DeepSeekPOW

_POW_ENDPOINT = "/chat/create_pow_challenge"
_POW_TARGET = "/api/v0/chat/completion"
_SESSION_ENDPOINT = "/chat_session/create"
_COMPLETION_ENDPOINT = "/chat/completion"


def _challenge_from(response: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return response["data"]["biz_data"]["challenge"]
    except (KeyError, TypeError) as exc:
        raise APIError("Invalid challenge response format from server") from exc


def _session_id_from(response: Dict[str, Any]) -> str:
    try:
        return response["data"]["biz_data"]["id"]
    except (KeyError, TypeError) as exc:
        raise APIError("Invalid session creation response format from server") from exc


def _completion_payload(
    session_id: str,
    prompt: str,
    parent_message_id: Optional[str],
    thinking: bool,
    search: bool,
) -> Dict[str, Any]:
    return {
        "chat_session_id": session_id,
        "parent_message_id": parent_message_id,
        "prompt": prompt,
        "ref_file_ids": [],
        "thinking_enabled": thinking,
        "search_enabled": search,
    }


class DeepSeekSession:
    """Synchronous native session operations."""

    def __init__(self, transport: Transport, pow_solver: Optional[DeepSeekPOW] = None):
        self._transport = transport
        self._pow = pow_solver or DeepSeekPOW()

    def _pow_header(self) -> str:
        response = self._transport.request("POST", _POW_ENDPOINT, {"target_path": _POW_TARGET})
        return self._pow.solve_challenge(_challenge_from(response))

    def create_session(self) -> str:
        response = self._transport.request("POST", _SESSION_ENDPOINT, {"character_id": None})
        return _session_id_from(response)

    def completion(
        self,
        session_id: str,
        prompt: str,
        *,
        parent_message_id: Optional[str] = None,
        thinking: bool = False,
        search: bool = False,
    ) -> Iterator[StreamEvent]:
        if not prompt or not isinstance(prompt, str):
            raise ValueError("Prompt must be a non-empty string")
        if not session_id or not isinstance(session_id, str):
            raise ValueError("Chat session ID must be a non-empty string")

        pow_header = self._pow_header()
        payload = _completion_payload(session_id, prompt, parent_message_id, thinking, search)
        parser = ChunkParser()

        for line in self._transport.stream(
            "POST", _COMPLETION_ENDPOINT, payload, pow_response=pow_header
        ):
            event = parser.parse(line)
            if event is None:
                continue
            yield event
            if event.is_finish:
                break


class AsyncDeepSeekSession:
    """Asynchronous mirror of :class:`DeepSeekSession`."""

    def __init__(self, transport: AsyncTransport, pow_solver: Optional[DeepSeekPOW] = None):
        self._transport = transport
        self._pow = pow_solver or DeepSeekPOW()

    async def _pow_header(self) -> str:
        response = await self._transport.request(
            "POST", _POW_ENDPOINT, {"target_path": _POW_TARGET}
        )
        return self._pow.solve_challenge(_challenge_from(response))

    async def create_session(self) -> str:
        response = await self._transport.request(
            "POST", _SESSION_ENDPOINT, {"character_id": None}
        )
        return _session_id_from(response)

    async def completion(
        self,
        session_id: str,
        prompt: str,
        *,
        parent_message_id: Optional[str] = None,
        thinking: bool = False,
        search: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        if not prompt or not isinstance(prompt, str):
            raise ValueError("Prompt must be a non-empty string")
        if not session_id or not isinstance(session_id, str):
            raise ValueError("Chat session ID must be a non-empty string")

        pow_header = await self._pow_header()
        payload = _completion_payload(session_id, prompt, parent_message_id, thinking, search)
        parser = ChunkParser()

        async for line in self._transport.stream(
            "POST", _COMPLETION_ENDPOINT, payload, pow_response=pow_header
        ):
            event = parser.parse(line)
            if event is None:
                continue
            yield event
            if event.is_finish:
                break
